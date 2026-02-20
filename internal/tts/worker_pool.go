// Package tts — worker_pool.go implements an auto-scaling worker pool for synthesis requests.
// Manages concurrent synthesis workers, respects resource limits,
// and provides backpressure when overloaded.
package tts

import (
	"context"
	"fmt"
	"sync"
	"sync/atomic"
	"time"

	"github.com/tts-engine/tts-engine/internal/logging"
)

// WorkerPool manages synthesis workers with auto-scaling.
type WorkerPool struct {
	minWorkers    int
	maxWorkers    int
	activeWorkers int32
	totalJobs     int64
	pendingJobs   int64
	completedJobs int64
	failedJobs    int64
	queue         chan *WorkerJob
	quit          chan struct{}
	wg            sync.WaitGroup
	router        *LanguageRouter
	logger        *logging.Logger
}

// WorkerJob represents a synthesis job in the worker pool.
type WorkerJob struct {
	Request   *BackendRequest
	ResultCh  chan *WorkerResult
	Ctx       context.Context
	Priority  int       // Higher = sooner (0=normal, 1=high)
	QueuedAt  time.Time
}

// WorkerResult holds the result of a synthesis job.
type WorkerResult struct {
	Result   *BackendResult
	Error    error
	QueueMs  int64 // Time spent waiting in queue
	TotalMs  int64 // Total time including queue wait
}

// WorkerPoolStats provides pool metrics.
type WorkerPoolStats struct {
	MinWorkers     int   `json:"min_workers"`
	MaxWorkers     int   `json:"max_workers"`
	ActiveWorkers  int   `json:"active_workers"`
	PendingJobs    int64 `json:"pending_jobs"`
	CompletedJobs  int64 `json:"completed_jobs"`
	FailedJobs     int64 `json:"failed_jobs"`
	TotalJobs      int64 `json:"total_jobs"`
	QueueCapacity  int   `json:"queue_capacity"`
	QueueLength    int   `json:"queue_length"`
}

// NewWorkerPool creates a new auto-scaling worker pool.
func NewWorkerPool(minWorkers, maxWorkers int, router *LanguageRouter, logger *logging.Logger) *WorkerPool {
	if minWorkers <= 0 {
		minWorkers = 1
	}
	if maxWorkers <= 0 {
		maxWorkers = 4
	}
	if maxWorkers < minWorkers {
		maxWorkers = minWorkers
	}

	queueSize := maxWorkers * 10
	if queueSize < 20 {
		queueSize = 20
	}

	wp := &WorkerPool{
		minWorkers: minWorkers,
		maxWorkers: maxWorkers,
		queue:      make(chan *WorkerJob, queueSize),
		quit:       make(chan struct{}),
		router:     router,
		logger:     logger.WithComponent("worker-pool"),
	}

	// Start minimum workers
	for i := 0; i < minWorkers; i++ {
		wp.startWorker(i)
	}

	wp.logger.Info("worker pool started", "min_workers", minWorkers, "max_workers", maxWorkers, "queue_size", queueSize)
	return wp
}

// Submit sends a synthesis job to the worker pool.
// Returns a channel that will receive the result.
func (wp *WorkerPool) Submit(ctx context.Context, req *BackendRequest) <-chan *WorkerResult {
	resultCh := make(chan *WorkerResult, 1)

	job := &WorkerJob{
		Request:  req,
		ResultCh: resultCh,
		Ctx:      ctx,
		QueuedAt: time.Now(),
	}

	atomic.AddInt64(&wp.totalJobs, 1)
	atomic.AddInt64(&wp.pendingJobs, 1)

	// Try auto-scale if queue is building up
	queueLen := len(wp.queue)
	active := int(atomic.LoadInt32(&wp.activeWorkers))
	if queueLen > active && active < wp.maxWorkers {
		wp.startWorker(active)
	}

	select {
	case wp.queue <- job:
		wp.logger.Debug("job queued", "request_id", req.RequestID, "queue_len", queueLen+1)
	case <-ctx.Done():
		atomic.AddInt64(&wp.pendingJobs, -1)
		resultCh <- &WorkerResult{Error: ctx.Err()}
	default:
		// Queue full — reject
		atomic.AddInt64(&wp.pendingJobs, -1)
		atomic.AddInt64(&wp.failedJobs, 1)
		resultCh <- &WorkerResult{Error: fmt.Errorf("worker pool queue full, try again later")}
	}

	return resultCh
}

// SubmitSync submits a job and waits for the result synchronously.
func (wp *WorkerPool) SubmitSync(ctx context.Context, req *BackendRequest) (*BackendResult, error) {
	resultCh := wp.Submit(ctx, req)

	select {
	case result := <-resultCh:
		return result.Result, result.Error
	case <-ctx.Done():
		return nil, ctx.Err()
	}
}

// Stats returns current pool statistics.
func (wp *WorkerPool) Stats() WorkerPoolStats {
	return WorkerPoolStats{
		MinWorkers:    wp.minWorkers,
		MaxWorkers:    wp.maxWorkers,
		ActiveWorkers: int(atomic.LoadInt32(&wp.activeWorkers)),
		PendingJobs:   atomic.LoadInt64(&wp.pendingJobs),
		CompletedJobs: atomic.LoadInt64(&wp.completedJobs),
		FailedJobs:    atomic.LoadInt64(&wp.failedJobs),
		TotalJobs:     atomic.LoadInt64(&wp.totalJobs),
		QueueCapacity: cap(wp.queue),
		QueueLength:   len(wp.queue),
	}
}

// Shutdown gracefully shuts down the worker pool.
func (wp *WorkerPool) Shutdown(timeout time.Duration) {
	wp.logger.Info("shutting down worker pool...")
	close(wp.quit)

	done := make(chan struct{})
	go func() {
		wp.wg.Wait()
		close(done)
	}()

	select {
	case <-done:
		wp.logger.Info("worker pool shutdown complete")
	case <-time.After(timeout):
		wp.logger.Warn("worker pool shutdown timed out")
	}
}

func (wp *WorkerPool) startWorker(id int) {
	atomic.AddInt32(&wp.activeWorkers, 1)
	wp.wg.Add(1)

	go func(workerID int) {
		defer wp.wg.Done()
		defer atomic.AddInt32(&wp.activeWorkers, -1)

		wp.logger.Debug("worker started", "worker_id", workerID)

		for {
			select {
			case <-wp.quit:
				wp.logger.Debug("worker stopping", "worker_id", workerID)
				return

			case job, ok := <-wp.queue:
				if !ok {
					return
				}
				wp.processJob(workerID, job)
			}
		}
	}(id)
}

func (wp *WorkerPool) processJob(workerID int, job *WorkerJob) {
	start := time.Now()
	queueDuration := start.Sub(job.QueuedAt)

	atomic.AddInt64(&wp.pendingJobs, -1)

	// Check if context already cancelled
	if job.Ctx.Err() != nil {
		atomic.AddInt64(&wp.failedJobs, 1)
		job.ResultCh <- &WorkerResult{
			Error:   job.Ctx.Err(),
			QueueMs: queueDuration.Milliseconds(),
		}
		return
	}

	wp.logger.Debug("processing job",
		"worker_id", workerID,
		"request_id", job.Request.RequestID,
		"queue_wait_ms", queueDuration.Milliseconds())

	result, err := wp.router.Route(job.Request)

	totalDuration := time.Since(job.QueuedAt)

	if err != nil {
		atomic.AddInt64(&wp.failedJobs, 1)
		job.ResultCh <- &WorkerResult{
			Error:   err,
			QueueMs: queueDuration.Milliseconds(),
			TotalMs: totalDuration.Milliseconds(),
		}
	} else {
		atomic.AddInt64(&wp.completedJobs, 1)
		job.ResultCh <- &WorkerResult{
			Result:  result,
			QueueMs: queueDuration.Milliseconds(),
			TotalMs: totalDuration.Milliseconds(),
		}
	}
}

// Package tts — model_cache.go implements an LRU cache for loaded TTS models.
// Prevents repeated model loading for the same backend/language pair.
// Memory-budget-aware: evicts oldest entries when total exceeds configured limit.
package tts

import (
	"container/list"
	"sync"
	"time"

	"github.com/tts-engine/tts-engine/internal/logging"
)

// ModelCache provides LRU caching for model metadata and synthesis state.
type ModelCache struct {
	maxEntries  int
	maxMemoryMB int64
	entries     map[string]*list.Element
	lru         *list.List
	mu          sync.RWMutex
	hits        int64
	misses      int64
	evictions   int64
	logger      *logging.Logger
}

// CacheEntry holds a single cached item.
type CacheEntry struct {
	Key          string
	Backend      string
	Language     string
	SizeMB       int64
	LastAccessed time.Time
	CreatedAt    time.Time
	AccessCount  int64
	Data         interface{} // Backend-specific cached data (model handle, temp paths, etc.)
}

// CacheStats provides cache performance metrics.
type CacheStats struct {
	Entries     int     `json:"entries"`
	MaxEntries  int     `json:"max_entries"`
	MemoryMB    int64   `json:"memory_mb"`
	MaxMemoryMB int64   `json:"max_memory_mb"`
	Hits        int64   `json:"hits"`
	Misses      int64   `json:"misses"`
	HitRate     float64 `json:"hit_rate"`
	Evictions   int64   `json:"evictions"`
}

// NewModelCache creates a new LRU model cache.
func NewModelCache(maxEntries int, maxMemoryMB int64, logger *logging.Logger) *ModelCache {
	if maxEntries <= 0 {
		maxEntries = 20
	}
	if maxMemoryMB <= 0 {
		maxMemoryMB = 2048 // 2GB default
	}

	return &ModelCache{
		maxEntries:  maxEntries,
		maxMemoryMB: maxMemoryMB,
		entries:     make(map[string]*list.Element),
		lru:         list.New(),
		logger:      logger.WithComponent("model-cache"),
	}
}

// Get retrieves a cached model entry. Returns nil if not found.
func (mc *ModelCache) Get(key string) *CacheEntry {
	mc.mu.Lock()
	defer mc.mu.Unlock()

	elem, ok := mc.entries[key]
	if !ok {
		mc.misses++
		return nil
	}

	mc.hits++
	entry := elem.Value.(*CacheEntry)
	entry.LastAccessed = time.Now()
	entry.AccessCount++
	mc.lru.MoveToFront(elem)

	return entry
}

// Put adds or updates a cache entry.
func (mc *ModelCache) Put(key string, entry *CacheEntry) {
	mc.mu.Lock()
	defer mc.mu.Unlock()

	entry.Key = key
	entry.LastAccessed = time.Now()
	if entry.CreatedAt.IsZero() {
		entry.CreatedAt = time.Now()
	}

	// Update existing entry
	if elem, ok := mc.entries[key]; ok {
		mc.lru.MoveToFront(elem)
		elem.Value = entry
		return
	}

	// Evict if necessary
	for mc.lru.Len() >= mc.maxEntries {
		mc.evictOldest()
	}

	// Evict by memory if necessary
	for mc.currentMemoryMB()+entry.SizeMB > mc.maxMemoryMB && mc.lru.Len() > 0 {
		mc.evictOldest()
	}

	elem := mc.lru.PushFront(entry)
	mc.entries[key] = elem
}

// Remove deletes a specific entry from the cache.
func (mc *ModelCache) Remove(key string) {
	mc.mu.Lock()
	defer mc.mu.Unlock()

	if elem, ok := mc.entries[key]; ok {
		mc.removeElement(elem)
	}
}

// Clear removes all entries from the cache.
func (mc *ModelCache) Clear() {
	mc.mu.Lock()
	defer mc.mu.Unlock()

	mc.entries = make(map[string]*list.Element)
	mc.lru.Init()
	mc.logger.Info("model cache cleared")
}

// Stats returns cache performance statistics.
func (mc *ModelCache) Stats() CacheStats {
	mc.mu.RLock()
	defer mc.mu.RUnlock()

	total := mc.hits + mc.misses
	hitRate := 0.0
	if total > 0 {
		hitRate = float64(mc.hits) / float64(total)
	}

	return CacheStats{
		Entries:     mc.lru.Len(),
		MaxEntries:  mc.maxEntries,
		MemoryMB:    mc.currentMemoryMB(),
		MaxMemoryMB: mc.maxMemoryMB,
		Hits:        mc.hits,
		Misses:      mc.misses,
		HitRate:     hitRate,
		Evictions:   mc.evictions,
	}
}

// evictOldest removes the least recently used entry.
func (mc *ModelCache) evictOldest() {
	elem := mc.lru.Back()
	if elem == nil {
		return
	}
	mc.removeElement(elem)
	mc.evictions++
}

func (mc *ModelCache) removeElement(elem *list.Element) {
	mc.lru.Remove(elem)
	entry := elem.Value.(*CacheEntry)
	delete(mc.entries, entry.Key)
	mc.logger.Debug("cache entry evicted", "key", entry.Key, "backend", entry.Backend)
}

func (mc *ModelCache) currentMemoryMB() int64 {
	var total int64
	for e := mc.lru.Front(); e != nil; e = e.Next() {
		total += e.Value.(*CacheEntry).SizeMB
	}
	return total
}

// CacheKey generates a cache key for a backend+language+voice combination.
func CacheKey(backend, language, voiceID string) string {
	return backend + ":" + language + ":" + voiceID
}

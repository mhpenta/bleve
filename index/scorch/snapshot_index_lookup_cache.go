//  Copyright (c) 2026 Couchbase, Inc.
//
// Licensed under the Apache License, Version 2.0 (the "License");
// you may not use this file except in compliance with the License.
// You may obtain a copy of the License at
//
// 		http://www.apache.org/licenses/LICENSE-2.0
//
// Unless required by applicable law or agreed to in writing, software
// distributed under the License is distributed on an "AS IS" BASIS,
// WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
// See the License for the specific language governing permissions and
// limitations under the License.

package scorch

import (
	"encoding/binary"
	"sync"
)

// SnapshotLookupCacheBytes bounds the memory, per index snapshot, used to
// remember the results of term dictionary lookups that searches repeat, such
// as the terms a numeric range's sub-ranges hold. A snapshot never changes,
// so a remembered result is exactly what the lookup would compute again.
// When an entry would take the total past the bound, the cache is emptied
// first; an entry larger than a quarter of it is not kept. 0 disables it.
var SnapshotLookupCacheBytes = 16 << 20

// snapshotLookupCache holds remembered lookups for one IndexSnapshot; its
// zero value is ready to use. Values are shared by every search on the
// snapshot and must not be modified.
type snapshotLookupCache struct {
	m       sync.Mutex
	entries map[string]any
	size    int
}

func (c *snapshotLookupCache) get(key []byte) (any, bool) {
	if SnapshotLookupCacheBytes <= 0 {
		return nil, false
	}
	c.m.Lock()
	v, ok := c.entries[string(key)]
	c.m.Unlock()
	return v, ok
}

// put remembers v under key, counting size bytes for it besides the key.
func (c *snapshotLookupCache) put(key []byte, v any, size int) {
	limit := SnapshotLookupCacheBytes
	size += len(key) + 64 // map entry and header overhead, roughly
	if limit <= 0 || size > limit/4 {
		return
	}
	c.m.Lock()
	defer c.m.Unlock()
	if _, ok := c.entries[string(key)]; ok {
		return
	}
	if c.entries == nil || c.size+size > limit {
		c.entries = make(map[string]any)
		c.size = 0
	}
	c.entries[string(key)] = v
	c.size += size
}

// lookupCacheKey appends to dst a key made of kind, field and the parts, each
// length-prefixed so that different inputs never share a key.
func lookupCacheKey(dst []byte, kind byte, field string, parts ...[][]byte) []byte {
	dst = append(dst, kind)
	dst = binary.AppendUvarint(dst, uint64(len(field)))
	dst = append(dst, field...)
	for _, p := range parts {
		dst = binary.AppendUvarint(dst, uint64(len(p)))
		for _, b := range p {
			dst = binary.AppendUvarint(dst, uint64(len(b)))
			dst = append(dst, b...)
		}
	}
	return dst
}

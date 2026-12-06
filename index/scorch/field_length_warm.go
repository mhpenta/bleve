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
	"runtime"
	"sort"
	"sync/atomic"
	"time"
)

// WarmFieldLengthStats registers fields whose BM25 field length statistics
// should be kept warm and computes them in the background for the segments
// of the current root. Segments that the introducer installs later (new
// batches and merges) are warmed as they are introduced. A query that needs
// the statistics before the background work is done computes them itself,
// or waits for the computation already in flight.
func (s *Scorch) WarmFieldLengthStats(fields []string) {
	for _, field := range fields {
		s.bm25Fields.Store(field, struct{}{})
	}
	root := s.currentSnapshot()
	if root == nil {
		return
	}
	defer func() { _ = root.DecRef() }()
	s.warmFieldLengthStats(root.segment, fields)
}

// registerBM25Field records a field for which a query asked for field
// length statistics, so that segments introduced later are warmed for it.
func (s *Scorch) registerBM25Field(field string) {
	s.bm25Fields.LoadOrStore(field, struct{}{})
}

func (s *Scorch) bm25FieldList() []string {
	var rv []string
	s.bm25Fields.Range(func(k, _ interface{}) bool {
		rv = append(rv, k.(string))
		return true
	})
	sort.Strings(rv)
	return rv
}

// warmNewSegments warms the registered fields for segments that have just
// been installed in the root. Called by the introducer.
func (s *Scorch) warmNewSegments(segs []*SegmentSnapshot) {
	if len(segs) == 0 {
		return
	}
	if fields := s.bm25FieldList(); len(fields) > 0 {
		s.warmFieldLengthStats(segs, fields)
	}
}

// warmFieldLengthStats computes the field length statistics of each segment
// in a background goroutine, at most bm25WarmConcurrency at a time. Each
// goroutine holds a reference on its segment and is tracked by asyncTasks,
// so Close waits for it; it stops between fields once the index closes.
func (s *Scorch) warmFieldLengthStats(segs []*SegmentSnapshot, fields []string) {
	s.bm25WarmOnce.Do(func() {
		n := runtime.GOMAXPROCS(0) / 2
		if n < 1 {
			n = 1
		}
		s.bm25WarmSem = make(chan struct{}, n)
	})
	closeCh := s.closeCh
	for _, ss := range segs {
		if ss.cachedMeta == nil {
			continue
		}
		ss.segment.AddRef()
		s.asyncTasks.Add(1)
		atomic.AddUint64(&s.stats.TotFieldLengthStatsWarmBeg, 1)
		go func(ss *SegmentSnapshot) {
			defer s.asyncTasks.Done()
			defer atomic.AddUint64(&s.stats.TotFieldLengthStatsWarmEnd, 1)
			defer func() { _ = ss.segment.DecRef() }()
			select {
			case s.bm25WarmSem <- struct{}{}:
			case <-closeCh:
				return
			}
			defer func() { <-s.bm25WarmSem }()
			start := time.Now()
			defer func() {
				atomic.AddUint64(&s.stats.TotFieldLengthStatsWarmNs, uint64(time.Since(start)))
			}()
			for _, field := range fields {
				select {
				case <-closeCh:
					return
				default:
				}
				// errors are not cached; a query retries lazily
				_, _, _ = ss.FieldLengthStats(field)
			}
		}(ss)
	}
}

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
	"context"
	"fmt"
	"math/rand"
	"reflect"
	"sync"
	"sync/atomic"
	"testing"

	"github.com/blevesearch/bleve/v2/document"
	"github.com/blevesearch/bleve/v2/search"
	index "github.com/blevesearch/bleve_index_api"
)

// lookupCacheTestIndex returns an open index whose field "f" holds random
// short keys over rangesTestAlphabet, in several segments, with updates and
// deletions. addBatch indexes one more batch (a new snapshot).
func lookupCacheTestIndex(t *testing.T, rng *rand.Rand) (idx *Scorch,
	addBatch func(n int)) {
	t.Helper()
	i, err := NewScorch(Name, map[string]interface{}{"path": t.TempDir()},
		index.NewAnalysisQueue(1))
	if err != nil {
		t.Fatal(err)
	}
	if err = i.Open(); err != nil {
		t.Fatal(err)
	}
	t.Cleanup(func() { _ = i.Close() })
	next := 0
	addBatch = func(n int) {
		batch := index.NewBatch()
		for j := 0; j < n; j++ {
			id := fmt.Sprint(next)
			if next > 0 && rng.Intn(10) == 0 {
				id = fmt.Sprint(rng.Intn(next)) // an update
			} else {
				next++
			}
			doc := document.NewDocument(id)
			for k := 0; k < 1+rng.Intn(2); k++ {
				key := randomRangesKey(rng, 4)
				if len(key) == 0 {
					key = []byte{0x20}
				}
				doc.AddField(document.NewTextField("f", nil, key))
			}
			batch.Update(doc)
		}
		for j := 0; j < n/20 && next > 0; j++ {
			batch.Delete(fmt.Sprint(rng.Intn(next)))
		}
		if err := i.Batch(batch); err != nil {
			t.Fatal(err)
		}
	}
	return i.(*Scorch), addBatch
}

func termsInRanges(t *testing.T, r index.IndexReader, starts, ends [][]byte) [][]byte {
	t.Helper()
	fdc, err := r.(index.IndexReaderContains).FieldDictContains("f")
	if err != nil {
		t.Fatal(err)
	}
	defer fdc.(index.FieldDict).Close()
	got, err := fdc.(*IndexSnapshotFieldDict).TermsInRanges(starts, ends)
	if err != nil {
		t.Fatal(err)
	}
	return got
}

// TestTermsInRangesLookupCache checks that remembered range listings are
// exactly the listings computed without the cache: when first remembered,
// when reused, after a caller modifies a returned list, when the cache is
// emptied for space, and on a newer snapshot, which must not see an older
// snapshot's listings.
func TestTermsInRangesLookupCache(t *testing.T) {
	defer func(v int) { SnapshotLookupCacheBytes = v }(SnapshotLookupCacheBytes)
	rng := rand.New(rand.NewSource(7))
	idx, addBatch := lookupCacheTestIndex(t, rng)
	for _, n := range []int{300, 120, 40} {
		addBatch(n)
	}
	type query struct{ starts, ends [][]byte }
	var queries []query
	for k := 0; k < 150; k++ {
		s, e := randomRanges(rng)
		queries = append(queries, query{s, e})
	}

	for round, limit := range []int{16 << 20, 2048} { // ample; emptied often
		var readers []index.IndexReader
		for snap := 0; snap < 3; snap++ {
			if snap > 0 {
				addBatch(30) // a new snapshot with new keys
			}
			r, err := idx.Reader()
			if err != nil {
				t.Fatal(err)
			}
			defer r.Close()
			readers = append(readers, r)
		}
		for pass := 0; pass < 3; pass++ {
			for ri, r := range readers {
				for qi, q := range queries {
					SnapshotLookupCacheBytes = 0
					want := termsInRanges(t, r, q.starts, q.ends)
					SnapshotLookupCacheBytes = limit
					got := termsInRanges(t, r, q.starts, q.ends)
					if !reflect.DeepEqual(got, want) {
						t.Fatalf("limit %d pass %d snapshot %d query %d: got %q, want %q",
							limit, pass, ri, qi, got, want)
					}
					// A caller may reorder or replace entries of its list.
					for j := range got {
						got[j] = nil
					}
				}
			}
		}
		if round == 0 {
			s := readers[0].(*IndexSnapshot)
			s.lookups.m.Lock()
			n := len(s.lookups.entries)
			s.lookups.m.Unlock()
			if n == 0 {
				t.Fatal("nothing was remembered")
			}
		}
	}
}

// unadornedTermsDocs returns the documents, IO bytes reported and search
// cost recorded for an UnadornedTermsReader over terms in field "f".
func unadornedTermsDocs(t *testing.T, r index.IndexReader, terms [][]byte) ([]string, uint64, uint64) {
	t.Helper()
	var ioBytes, cost uint64
	ctx := context.WithValue(context.Background(), search.SearchIOStatsCallbackKey,
		search.SearchIOStatsCallbackFunc(func(n uint64) { ioBytes += n }))
	ctx = context.WithValue(ctx, search.SearchIncrementalCostKey,
		search.SearchIncrementalCostCallbackFn(func(_ search.SearchIncrementalCostCallbackMsg,
			_ search.SearchQueryType, n uint64) {
			cost += n
		}))
	fdc, err := r.(index.IndexReaderContains).FieldDictContains("f")
	if err != nil {
		t.Fatal(err)
	}
	defer fdc.(index.FieldDict).Close()
	tfr, err := fdc.(*IndexSnapshotFieldDict).UnadornedTermsReader(ctx, terms)
	if err != nil || tfr == nil {
		t.Fatalf("UnadornedTermsReader: %v, %v", tfr, err)
	}
	defer tfr.Close()
	var docs []string
	for {
		d, err := tfr.Next(nil)
		if err != nil {
			t.Fatal(err)
		}
		if d == nil {
			break
		}
		docs = append(docs, string(d.ID))
	}
	return docs, ioBytes, cost
}

// TestUnadornedTermsReaderLookupCache checks that remembered unions return
// exactly the documents, IO bytes and search cost of unions built without
// the cache, across snapshots with updates and deletions, when reused, and
// when the cache is emptied for space; and that it starts one term searcher
// either way.
func TestUnadornedTermsReaderLookupCache(t *testing.T) {
	defer func(v int) { SnapshotLookupCacheBytes = v }(SnapshotLookupCacheBytes)
	rng := rand.New(rand.NewSource(9))
	idx, addBatch := lookupCacheTestIndex(t, rng)
	for _, n := range []int{400, 150, 60} {
		addBatch(n)
	}
	var lists [][][]byte
	for k := 0; k < 120; k++ {
		var terms [][]byte
		for j := 0; j < 1+rng.Intn(8); j++ {
			terms = append(terms, randomRangesKey(rng, 3))
		}
		lists = append(lists, terms)
	}
	started := func() uint64 { return atomic.LoadUint64(&idx.stats.TotTermSearchersStarted) }
	for _, limit := range []int{16 << 20, 4096} {
		nonEmpty := 0
		var readers []index.IndexReader
		for snap := 0; snap < 3; snap++ {
			if snap > 0 {
				addBatch(40)
			}
			r, err := idx.Reader()
			if err != nil {
				t.Fatal(err)
			}
			defer r.Close()
			readers = append(readers, r)
		}
		for pass := 0; pass < 3; pass++ {
			for ri, r := range readers {
				for li, terms := range lists {
					SnapshotLookupCacheBytes = 0
					s0 := started()
					want, wantIO, wantCost := unadornedTermsDocs(t, r, terms)
					s1 := started()
					SnapshotLookupCacheBytes = limit
					got, gotIO, gotCost := unadornedTermsDocs(t, r, terms)
					s2 := started()
					if !reflect.DeepEqual(got, want) || gotIO != wantIO || gotCost != wantCost {
						t.Fatalf("limit %d pass %d snapshot %d list %d: %d docs io %d cost %d, want %d docs io %d cost %d",
							limit, pass, ri, li, len(got), gotIO, gotCost, len(want), wantIO, wantCost)
					}
					if s1-s0 != 1 || s2-s1 != 1 {
						t.Fatalf("term searchers started: %d without cache, %d with", s1-s0, s2-s1)
					}
					if len(want) > 0 {
						nonEmpty++
					}
				}
			}
		}
		s := readers[0].(*IndexSnapshot)
		s.lookups.m.Lock()
		n := len(s.lookups.entries)
		s.lookups.m.Unlock()
		t.Logf("limit %d: %d of %d unions non-empty; %d remembered on the first snapshot",
			limit, nonEmpty, 3*len(readers)*len(lists), n)
		if nonEmpty == 0 || n == 0 {
			t.Fatal("test did not exercise remembered, non-empty unions")
		}
	}
}

// TestUnadornedTermsReaderLookupCacheConcurrent reads remembered unions from
// many goroutines at once (run with -race).
func TestUnadornedTermsReaderLookupCacheConcurrent(t *testing.T) {
	rng := rand.New(rand.NewSource(10))
	idx, addBatch := lookupCacheTestIndex(t, rng)
	addBatch(800)
	addBatch(100)
	r, err := idx.Reader()
	if err != nil {
		t.Fatal(err)
	}
	defer r.Close()
	var lists [][][]byte
	for k := 0; k < 6; k++ {
		var terms [][]byte
		for j := 0; j < 2+rng.Intn(6); j++ {
			terms = append(terms, randomRangesKey(rng, 2))
		}
		lists = append(lists, terms)
	}
	want := make([][]string, len(lists))
	for k, terms := range lists {
		want[k], _, _ = unadornedTermsDocs(t, r, terms)
	}
	var wg sync.WaitGroup
	errs := make(chan string, 64)
	for g := 0; g < 8; g++ {
		wg.Add(1)
		go func(g int) {
			defer wg.Done()
			for n := 0; n < 40; n++ {
				k := (g + n) % len(lists)
				if got, _, _ := unadornedTermsDocs(t, r, lists[k]); !reflect.DeepEqual(got, want[k]) {
					errs <- fmt.Sprintf("goroutine %d list %d: %d docs, want %d", g, k, len(got), len(want[k]))
					return
				}
			}
		}(g)
	}
	wg.Wait()
	close(errs)
	for e := range errs {
		t.Error(e)
	}
}

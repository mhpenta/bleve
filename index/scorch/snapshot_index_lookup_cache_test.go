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
	"fmt"
	"math/rand"
	"reflect"
	"testing"

	"github.com/blevesearch/bleve/v2/document"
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

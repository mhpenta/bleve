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

package searcher

import (
	"bytes"
	"context"
	"fmt"
	"math"
	"math/rand"
	"os"
	"reflect"
	"sort"
	"strconv"
	"testing"

	"github.com/blevesearch/bleve/v2/analysis"
	"github.com/blevesearch/bleve/v2/analysis/tokenizer/single"
	"github.com/blevesearch/bleve/v2/document"
	"github.com/blevesearch/bleve/v2/index/scorch"
	"github.com/blevesearch/bleve/v2/numeric"
	"github.com/blevesearch/bleve/v2/search"
	index "github.com/blevesearch/bleve_index_api"
)

// Above this many candidates the test doesn't run the old enumeration (it
// would take too long); the brute-force oracle still checks the new path.
const maxOldCandidates = 200000

var rangeTestKeywordAnalyzer = &analysis.DefaultAnalyzer{Tokenizer: single.NewSingleTokenTokenizer()}

var int64Edges = []int64{
	math.MinInt64, math.MinInt64 + 1, math.MinInt64 + 15, math.MinInt64 + 16,
	-1 << 32, -16, -1, 0, 1, 15, 16, 1 << 32,
	math.MaxInt64 - 16, math.MaxInt64 - 15, math.MaxInt64 - 1, math.MaxInt64,
	numeric.Float64ToInt64(math.Inf(-1)), numeric.Float64ToInt64(math.Inf(1)),
	numeric.Float64ToInt64(-math.MaxFloat64), numeric.Float64ToInt64(math.MaxFloat64),
	numeric.Float64ToInt64(0), numeric.Float64ToInt64(math.Copysign(0, -1)),
}

// randomValues returns int64 sortable values to index, in one of several
// distributions.
func randomValues(rng *rand.Rand, n int) []int64 {
	vals := make([]int64, n)
	mode := rng.Intn(5)
	center := int64(rng.Uint64())
	for i := range vals {
		switch mode {
		case 0: // anywhere
			vals[i] = int64(rng.Uint64())
		case 1: // sparse IDs, like filing IDs
			vals[i] = numeric.Float64ToInt64(float64(32019324000000 + rng.Int63n(1<<20)))
		case 2: // small integers and their negatives, as floats
			vals[i] = numeric.Float64ToInt64(float64(rng.Intn(2000) - 1000))
		case 3: // clustered around a random point
			vals[i] = center + rng.Int63n(1<<16) - 1<<15
		default: // edges
			vals[i] = int64Edges[rng.Intn(len(int64Edges))]
		}
	}
	return vals
}

type rangeTestIndex struct {
	idx    index.Index
	values map[string]int64 // doc ID -> value, numeric docs only
}

// buildRangeTestIndex indexes the values into field "n" over several
// batches (segments). Some documents instead hold keyword text in "n" that
// looks like prefix-coded terms of the wrong length, and some numeric
// documents are deleted again.
func buildRangeTestIndex(t *testing.T, rng *rand.Rand, withText bool) *rangeTestIndex {
	t.Helper()
	idx, err := scorch.NewScorch(scorch.Name, map[string]interface{}{"path": t.TempDir()},
		index.NewAnalysisQueue(1))
	if err != nil {
		t.Fatal(err)
	}
	if err = idx.Open(); err != nil {
		t.Fatal(err)
	}
	t.Cleanup(func() { _ = idx.Close() })

	rv := &rangeTestIndex{idx: idx, values: map[string]int64{}}
	segments := 1 + rng.Intn(6)
	docID := 0
	for s := 0; s < segments; s++ {
		batch := index.NewBatch()
		for _, v := range randomValues(rng, 1+rng.Intn(40)) {
			id := strconv.Itoa(docID)
			docID++
			doc := document.NewDocument(id)
			doc.AddField(document.NewNumericField("n", nil, numeric.Int64ToFloat64(v)))
			batch.Update(doc)
			rv.values[id] = v
		}
		if withText {
			for i := 0; i < 3; i++ {
				id := strconv.Itoa(docID)
				docID++
				// a prefix-coded term with a byte dropped or added
				term := numeric.MustNewPrefixCodedInt64(int64(rng.Uint64()), uint(4*rng.Intn(16)))
				if rng.Intn(2) == 0 {
					term = term[:len(term)-1]
				} else {
					term = append(term, byte(rng.Intn(128)))
				}
				doc := document.NewDocument(id)
				doc.AddField(document.NewTextFieldWithAnalyzer("n", nil, term, rangeTestKeywordAnalyzer))
				batch.Update(doc)
			}
		}
		if s > 0 && rng.Intn(2) == 0 {
			victim := strconv.Itoa(rng.Intn(docID))
			batch.Delete(victim)
			delete(rv.values, victim)
		}
		if err = idx.Batch(batch); err != nil {
			t.Fatal(err)
		}
	}
	return rv
}

// randomBound picks a range end: an indexed value, a neighbour of one, an
// edge or anything.
func randomBound(rng *rand.Rand, vals []int64) int64 {
	switch rng.Intn(4) {
	case 0:
		if len(vals) > 0 {
			return vals[rng.Intn(len(vals))]
		}
	case 1:
		if len(vals) > 0 {
			v := vals[rng.Intn(len(vals))]
			if rng.Intn(2) == 0 && v != math.MaxInt64 {
				return v + 1
			} else if v != math.MinInt64 {
				return v - 1
			}
		}
	case 2:
		return int64Edges[rng.Intn(len(int64Edges))]
	}
	return int64(rng.Uint64())
}

// bruteForceTerms lists every term of the field and keeps those that
// termRange.Enumerate could produce: same length as a sub-range's endpoints
// and between them.
func bruteForceTerms(t *testing.T, r index.IndexReader, field string, ranges termRanges) [][]byte {
	t.Helper()
	fd, err := r.FieldDict(field)
	if err != nil {
		t.Fatal(err)
	}
	defer fd.Close()
	var all [][]byte
	for de, err := fd.Next(); de != nil || err != nil; de, err = fd.Next() {
		if err != nil {
			t.Fatal(err)
		}
		all = append(all, []byte(de.Term))
	}
	var rv [][]byte
	for _, tr := range ranges {
		for _, term := range all {
			if len(term) == len(tr.startTerm) &&
				bytes.Compare(term, tr.startTerm) >= 0 && bytes.Compare(term, tr.endTerm) <= 0 {
				rv = append(rv, term)
			}
		}
	}
	return rv
}

func hitsOf(t *testing.T, s search.Searcher, r index.IndexReader) []string {
	t.Helper()
	defer s.Close()
	ctx := &search.SearchContext{DocumentMatchPool: search.NewDocumentMatchPool(s.DocumentMatchPoolSize(), 0)}
	var rv []string
	for dm, err := s.Next(ctx); dm != nil || err != nil; dm, err = s.Next(ctx) {
		if err != nil {
			t.Fatal(err)
		}
		id, err := r.ExternalID(dm.IndexInternalID)
		if err != nil {
			t.Fatal(err)
		}
		rv = append(rv, fmt.Sprintf("%s:%x", id, math.Float64bits(dm.Score)))
		ctx.DocumentMatchPool.Put(dm)
	}
	return rv
}

// totalCandidates is the exact candidate count (saturating), for logging.
func totalCandidates(ranges termRanges) uint64 {
	var n uint64
	for _, r := range ranges {
		c := r.numCandidates()
		if c > math.MaxUint64-n {
			return math.MaxUint64
		}
		n += c
	}
	return n
}

// TestNumericRangeTermsInRanges checks, on random multi-segment indexes and
// random ranges (int64 edges, inclusive and exclusive bounds, open ends),
// that listing the indexed terms (listIndexed) gives exactly the terms, in
// the same order, as the old Enumerate+Contains path and as a brute-force
// scan of the dictionary, and that NewNumericRangeSearcher matches the same
// documents with the same scores as a searcher over the old path's terms.
func TestNumericRangeTermsInRanges(t *testing.T) {
	seed := int64(20261205)
	if s := os.Getenv("NUMERIC_RANGE_TEST_SEED"); s != "" {
		seed, _ = strconv.ParseInt(s, 10, 64)
	}
	trials := 40
	if testing.Short() {
		trials = 8
	}
	t.Logf("seed %d", seed)
	rng := rand.New(rand.NewSource(seed))
	ctx := context.Background()
	opts := search.SearcherOptions{}
	scoreless := search.SearcherOptions{Score: "none"}
	var checked, oldSkipped, nonEmpty, listedPath, unionPath int
	for trial := 0; trial < trials; trial++ {
		ti := buildRangeTestIndex(t, rng, trial%2 == 1)
		reader, err := ti.idx.Reader()
		if err != nil {
			t.Fatal(err)
		}
		var vals []int64
		for _, v := range ti.values {
			vals = append(vals, v)
		}
		for q := 0; q < 50; q++ {
			lo, hi := randomBound(rng, vals), randomBound(rng, vals)
			if rng.Intn(4) != 0 && lo > hi {
				lo, hi = hi, lo
			}
			incMin, incMax := rng.Intn(2) == 0, rng.Intn(2) == 0
			var min, max *float64
			if rng.Intn(8) != 0 {
				f := numeric.Int64ToFloat64(lo)
				min = &f
			}
			if rng.Intn(8) != 0 {
				f := numeric.Int64ToFloat64(hi)
				max = &f
			}
			// the same bounds as NewNumericRangeSearcher computes
			minInt64, maxInt64 := int64(math.MinInt64), int64(math.MaxInt64)
			minInt64 = numeric.Float64ToInt64(math.Inf(-1))
			if min != nil {
				minInt64 = numeric.Float64ToInt64(*min)
			}
			if !incMin && minInt64 != math.MaxInt64 {
				minInt64++
			}
			maxInt64 = numeric.Float64ToInt64(math.Inf(1))
			if max != nil {
				maxInt64 = numeric.Float64ToInt64(*max)
			}
			if !incMax && maxInt64 != math.MinInt64 {
				maxInt64--
			}
			ranges := splitInt64Range(minInt64, maxInt64, 4)
			desc := fmt.Sprintf("trial %d query %d: [%d, %d] (min nil %v, max nil %v, incl %v/%v)",
				trial, q, minInt64, maxInt64, min == nil, max == nil, incMin, incMax)

			fdc, err := reader.(index.IndexReaderContains).FieldDictContains("n")
			if err != nil {
				t.Fatal(err)
			}
			isIndexed := func(term []byte) bool {
				found, err := fdc.Contains(term)
				return err == nil && found
			}
			lister, ok := fdc.(termsInRangesLister)
			if !ok {
				t.Fatal("scorch FieldDictContains doesn't implement TermsInRanges")
			}

			want := bruteForceTerms(t, reader, "n", ranges)
			if len(want) > 0 {
				nonEmpty++
			}
			var old [][]byte
			oldRan := totalCandidates(ranges) <= maxOldCandidates
			if oldRan {
				old = ranges.Enumerate(isIndexed) // the old path
				if !reflect.DeepEqual(old, want) && !(len(old) == 0 && len(want) == 0) {
					t.Fatalf("%s: old path %x, brute force %x", desc, old, want)
				}
			} else {
				oldSkipped++
			}
			got, err := ranges.listIndexed(lister, isIndexed)
			if err != nil {
				t.Fatal(err)
			}
			if len(got) != len(want) || (len(want) > 0 && !reflect.DeepEqual(got, want)) {
				t.Fatalf("%s: listed %x, want %x", desc, got, want)
			}
			if ranges.candidatesExceed(numericRangeListMinCandidates) {
				listedPath++
			}
			checked++

			// Hits and scores: the public constructor vs a searcher over
			// the old (or, when the old path was skipped, brute-force) terms.
			ref := old
			if !oldRan {
				ref = want
			}
			if tooManyClauses(len(ref)) {
				continue
			}
			gotS, err := NewNumericRangeSearcher(ctx, reader, min, max, &incMin, &incMax, "n", 1.0, opts)
			if err != nil {
				t.Fatal(err)
			}
			wantS, err := NewMultiTermSearcherBytes(ctx, reader, ref, "n", 1.0, opts, true)
			if err != nil {
				t.Fatal(err)
			}
			gotHits, wantHits := hitsOf(t, gotS, reader), hitsOf(t, wantS, reader)
			if !reflect.DeepEqual(gotHits, wantHits) {
				t.Fatalf("%s: hits %v, want %v", desc, gotHits, wantHits)
			}

			// Scoreless: with several terms, NewNumericRangeSearcher builds
			// the per-segment union directly (one term searcher started
			// instead of one per term plus the optimized one). Compare with
			// the multi-term searcher over the same terms, with and without
			// scorch's unadorned disjunction optimization.
			started := termSearchersStarted(t, ti.idx)
			gotS, err = NewNumericRangeSearcher(ctx, reader, min, max, &incMin, &incMax, "n", 1.0, scoreless)
			if err != nil {
				t.Fatal(err)
			}
			if n := termSearchersStarted(t, ti.idx) - started; len(ref) > 1 {
				if n != 1 {
					t.Fatalf("%s: %d terms, %d term searchers started; want the direct union", desc, len(ref), n)
				}
				unionPath++
			}
			gotHits = hitsOf(t, gotS, reader)
			for _, optimize := range []bool{true, false} {
				scorch.OptimizeDisjunctionUnadorned = optimize
				wantS, err = NewMultiTermSearcherBytes(ctx, reader, ref, "n", 1.0, scoreless, true)
				scorch.OptimizeDisjunctionUnadorned = true
				if err != nil {
					t.Fatal(err)
				}
				if wantHits = hitsOf(t, wantS, reader); !reflect.DeepEqual(gotHits, wantHits) {
					t.Fatalf("%s: scoreless hits %v, want %v (unadorned optimization %v)", desc, gotHits, wantHits, optimize)
				}
			}
		}
		if err = reader.Close(); err != nil {
			t.Fatal(err)
		}
	}
	t.Logf("checked %d ranges (%d with indexed terms, %d above the listing threshold, %d scoreless with a direct union); old path skipped for %d with more than %d candidates",
		checked, nonEmpty, listedPath, unionPath, oldSkipped, maxOldCandidates)
	if unionPath < checked/10 {
		t.Errorf("only %d of %d ranges took the scoreless direct union", unionPath, checked)
	}
	if listedPath < checked/10 || listedPath > checked*9/10 {
		t.Errorf("%d of %d ranges take the listing path; want both paths well covered", listedPath, checked)
	}
	if nonEmpty < checked/4 {
		t.Errorf("only %d of %d ranges matched any term; generator too weak", nonEmpty, checked)
	}
}

// TestNumericRangeSearcherNarrowFloatRange is the case from bleve issue
// #1707: a narrow range of non-integer floats, which splits into sub-ranges
// with millions of candidate values. Listing the indexed terms finds the
// same documents without visiting the candidates.
func TestNumericRangeSearcherNarrowFloatRange(t *testing.T) {
	idx, err := scorch.NewScorch(scorch.Name, map[string]interface{}{"path": t.TempDir()},
		index.NewAnalysisQueue(1))
	if err != nil {
		t.Fatal(err)
	}
	if err = idx.Open(); err != nil {
		t.Fatal(err)
	}
	defer idx.Close()
	batch := index.NewBatch()
	for i, v := range []float64{1.9998, 1.99995, 2.0, 2.00005, 2.0002, 3} {
		doc := document.NewDocument(strconv.Itoa(i))
		doc.AddField(document.NewNumericField("price", nil, v))
		batch.Update(doc)
	}
	if err = idx.Batch(batch); err != nil {
		t.Fatal(err)
	}
	reader, err := idx.Reader()
	if err != nil {
		t.Fatal(err)
	}
	defer reader.Close()

	min, max, f := 1.9999, 2.0001, false
	s, err := NewNumericRangeSearcher(context.Background(), reader, &min, &max, &f, &f, "price", 1.0, search.SearcherOptions{})
	if err != nil {
		t.Fatal(err)
	}
	var ids []string
	for _, h := range hitsOf(t, s, reader) {
		ids = append(ids, h[:bytes.IndexByte([]byte(h), ':')])
	}
	sort.Strings(ids) // hits come in internal doc number order
	if want := []string{"1", "2", "3"}; !reflect.DeepEqual(ids, want) {
		t.Errorf("got %v, want %v", ids, want)
	}
	ranges := splitInt64Range(numeric.Float64ToInt64(min)+1, numeric.Float64ToInt64(max)-1, 4)
	if c := totalCandidates(ranges); c < 1000000 {
		t.Errorf("expected millions of candidates, got %d", c)
	}
}

// termSearchersStarted returns scorch's count of term searchers started.
func termSearchersStarted(t *testing.T, idx index.Index) uint64 {
	t.Helper()
	v, ok := idx.(*scorch.Scorch).StatsMap()["TotTermSearchersStarted"].(uint64)
	if !ok {
		t.Fatal("no TotTermSearchersStarted stat")
	}
	return v
}

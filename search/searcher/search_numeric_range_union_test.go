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
	"context"
	"math"
	"reflect"
	"sort"
	"strings"
	"sync"
	"testing"
	"time"

	"github.com/blevesearch/bleve/v2/document"
	"github.com/blevesearch/bleve/v2/index/scorch"
	"github.com/blevesearch/bleve/v2/numeric"
	"github.com/blevesearch/bleve/v2/search"
	index "github.com/blevesearch/bleve_index_api"
)

// unionTestIndex builds a three-segment index of "date" values (ns since
// the epoch, as datetime fields store them):
//   - a document exactly at the cutoff and one 1 ns before it;
//   - a document with two values on either side of the cutoff
//     (multi-valued), and one whose two values are both before it;
//   - a document without the field;
//   - a document updated in a later segment (its old version is deleted)
//     and one deleted outright;
//   - enough spread-out dates that a "< cutoff" range has many terms.
func unionTestIndex(t *testing.T) (index.Index, int64) {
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

	cutoff := time.Date(2026, 1, 1, 0, 0, 0, 0, time.UTC).UnixNano()
	day := int64(24 * time.Hour)
	doc := func(id string, vals ...int64) *document.Document {
		d := document.NewDocument(id)
		for _, v := range vals {
			d.AddField(document.NewNumericField("date", nil, numeric.Int64ToFloat64(v)))
		}
		d.AddField(document.NewTextField("body", nil, []byte(id)))
		return d
	}
	batches := [][]*document.Document{
		{doc("at-cutoff", cutoff), doc("just-before", cutoff-1), doc("updated", cutoff-400*day),
			doc("deleted", cutoff-401*day), doc("no-date")},
		{doc("multi-straddle", cutoff-3*day, cutoff+3*day), doc("multi-before", cutoff-5*day, cutoff-9*day),
			doc("updated", cutoff+10*day)},
		{doc("late", cutoff+day)},
	}
	for i := 0; i < 300; i++ {
		b := i % len(batches)
		batches[b] = append(batches[b], doc("d"+strings.Repeat("x", i%3)+string(rune('a'+i%26))+time.Duration(i).String(), cutoff-int64(i+1)*37*day/3))
	}
	for b, docs := range batches {
		batch := index.NewBatch()
		for _, d := range docs {
			batch.Update(d)
		}
		if b == 2 {
			batch.Delete("deleted")
		}
		if err = idx.Batch(batch); err != nil {
			t.Fatal(err)
		}
	}
	return idx, cutoff
}

func externalIDs(t *testing.T, s search.Searcher, r index.IndexReader) []string {
	t.Helper()
	hits := hitsOf(t, s, r) // closes s
	ids := make([]string, len(hits))
	for i, h := range hits {
		ids[i] = h[:strings.LastIndexByte(h, ':')]
	}
	return ids
}

func TestNumericRangeScorelessUnion(t *testing.T) {
	idx, cutoff := unionTestIndex(t)
	r, err := idx.Reader()
	if err != nil {
		t.Fatal(err)
	}
	defer r.Close()
	ctx := context.Background()
	scoreless := search.SearcherOptions{Score: "none"}
	f := func(v int64) *float64 { x := numeric.Int64ToFloat64(v); return &x }
	yes, no := true, false

	// reference: the generic path, the multi-term searcher over the terms
	// NewNumericRangeSearcher would use, without the unadorned optimization
	reference := func(min, max *float64, incMin, incMax bool) []string {
		t.Helper()
		lo, hi := int64(math.MinInt64), int64(math.MaxInt64)
		if min != nil {
			lo = numeric.Float64ToInt64(*min)
		}
		if max != nil {
			hi = numeric.Float64ToInt64(*max)
		}
		if min == nil {
			lo = numeric.Float64ToInt64(math.Inf(-1))
		}
		if max == nil {
			hi = numeric.Float64ToInt64(math.Inf(1))
		}
		if !incMin {
			lo++
		}
		if !incMax {
			hi--
		}
		terms := bruteForceTerms(t, r, "date", splitInt64Range(lo, hi, 4))
		scorch.OptimizeDisjunctionUnadorned = false
		defer func() { scorch.OptimizeDisjunctionUnadorned = true }()
		s, err := NewMultiTermSearcherBytes(ctx, r, terms, "date", 1, scoreless, true)
		if err != nil {
			t.Fatal(err)
		}
		return externalIDs(t, s, r)
	}

	for _, tc := range []struct {
		name           string
		min, max       *float64
		incMin, incMax bool
		want           []string // checked as a set, nil = don't check
		minTerms       int
	}{
		{"before exclusive cutoff", nil, f(cutoff), true, false, nil, 2},
		{"before inclusive cutoff", nil, f(cutoff), true, true, nil, 2},
		{"exactly the cutoff", f(cutoff), f(cutoff), true, true, []string{"at-cutoff"}, 1},
		{"after exclusive cutoff", f(cutoff), nil, false, true,
			[]string{"late", "multi-straddle", "updated"}, 2},
		{"empty", f(cutoff + 1000), f(cutoff - 1000), true, true, []string{}, 0},
		{"straddling 1 ns", f(cutoff - 1), f(cutoff), true, true, []string{"at-cutoff", "just-before"}, 2},
		{"everything", nil, nil, true, true, nil, 2},
	} {
		t.Run(tc.name, func(t *testing.T) {
			started := termSearchersStarted(t, idx)
			s, err := NewNumericRangeSearcher(ctx, r, tc.min, tc.max, &tc.incMin, &tc.incMax, "date", 1, scoreless)
			if err != nil {
				t.Fatal(err)
			}
			n := termSearchersStarted(t, idx) - started
			got := externalIDs(t, s, r)
			if want := reference(tc.min, tc.max, tc.incMin, tc.incMax); !reflect.DeepEqual(got, want) && !(len(got) == 0 && len(want) == 0) {
				t.Fatalf("got %v, generic path %v", got, want)
			}
			if tc.want != nil {
				sorted := append([]string(nil), got...)
				sort.Strings(sorted)
				if !reflect.DeepEqual(sorted, tc.want) && !(len(sorted) == 0 && len(tc.want) == 0) {
					t.Fatalf("got %v, want %v", sorted, tc.want)
				}
			}
			for _, id := range got {
				if id == "no-date" || id == "deleted" {
					t.Fatalf("matched %q", id)
				}
			}
			if seen := map[string]bool{}; true {
				for _, id := range got {
					if seen[id] {
						t.Fatalf("%q matched twice", id)
					}
					seen[id] = true
				}
			}
			if tc.minTerms > 1 && n != 1 {
				t.Errorf("%d term searchers started, want 1 (direct union)", n)
			}
		})
	}

	// with the 'before' cutoff: the old version of "updated" (in an older
	// segment) is deleted, and the multi-valued docs match once
	s, err := NewNumericRangeSearcher(ctx, r, nil, f(cutoff), &yes, &no, "date", 1, scoreless)
	if err != nil {
		t.Fatal(err)
	}
	got := externalIDs(t, s, r)
	has := map[string]bool{}
	for _, id := range got {
		has[id] = true
	}
	for id, want := range map[string]bool{"just-before": true, "multi-straddle": true, "multi-before": true,
		"at-cutoff": false, "updated": false, "late": false, "deleted": false, "no-date": false} {
		if has[id] != want {
			t.Errorf("before cutoff: %q matched %v, want %v", id, has[id], want)
		}
	}
	if len(got) != 303 { // 300 spread dates + just-before + 2 multi
		t.Errorf("before cutoff: %d hits, want 303", len(got))
	}
}

func TestNumericRangeScorelessUnionFallbacks(t *testing.T) {
	idx, cutoff := unionTestIndex(t)
	r, err := idx.Reader()
	if err != nil {
		t.Fatal(err)
	}
	defer r.Close()
	max := numeric.Int64ToFloat64(cutoff)
	yes, no := true, false
	build := func(ctx context.Context, opts search.SearcherOptions) ([]string, uint64) {
		t.Helper()
		started := termSearchersStarted(t, idx)
		s, err := NewNumericRangeSearcher(ctx, r, nil, &max, &yes, &no, "date", 1, opts)
		if err != nil {
			t.Fatal(err)
		}
		n := termSearchersStarted(t, idx) - started
		return externalIDs(t, s, r), n
	}
	union, n := build(context.Background(), search.SearcherOptions{Score: "none"})
	if n != 1 {
		t.Fatalf("direct union: %d term searchers started", n)
	}
	for name, tc := range map[string]struct {
		ctx       context.Context
		opts      search.SearcherOptions
		off       bool
		scoredOff bool
	}{
		"scored (scored optimization off)": {context.Background(), search.SearcherOptions{}, false, true},
		"term vectors":                     {context.Background(), search.SearcherOptions{Score: "none", IncludeTermVectors: true}, false, false},
		"disjunction over kNN":             {context.WithValue(context.Background(), search.IncludeScoreBreakdownKey, true), search.SearcherOptions{Score: "none"}, false, false},
		"optimization switched off":        {context.Background(), search.SearcherOptions{Score: "none"}, true, false},
		"term searcher limit":              {ctxWithTermSearcherLimit(1 << 20), search.SearcherOptions{Score: "none"}, false, false},
	} {
		t.Run(name, func(t *testing.T) {
			scorch.OptimizeDisjunctionUnadorned = !tc.off
			scorch.OptimizeScoredDisjunction = !tc.scoredOff
			defer func() {
				scorch.OptimizeDisjunctionUnadorned = true
				scorch.OptimizeScoredDisjunction = true
			}()
			got, n := build(tc.ctx, tc.opts)
			if n <= 1 {
				t.Errorf("%d term searchers started; want the generic path", n)
			}
			a, b := append([]string(nil), got...), append([]string(nil), union...)
			sort.Strings(a)
			sort.Strings(b)
			if !reflect.DeepEqual(a, b) {
				t.Errorf("hits %v, direct union %v", a, b)
			}
		})
	}
}

// TestNumericRangeScorelessUnionTermSearcherLimit checks that a per-search
// term searcher limit is reached by a scoreless range exactly as by the term
// searchers the range would build one by one: the direct union is not used,
// and so does not count as a single searcher.
func TestNumericRangeScorelessUnionTermSearcherLimit(t *testing.T) {
	idx, cutoff := unionTestIndex(t)
	r, err := idx.Reader()
	if err != nil {
		t.Fatal(err)
	}
	defer r.Close()
	max := numeric.Int64ToFloat64(cutoff)
	yes, no := true, false
	opts := search.SearcherOptions{Score: "none"}
	s, err := NewNumericRangeSearcher(ctxWithTermSearcherLimit(1), r, nil, &max,
		&yes, &no, "date", 1, opts)
	if err == nil {
		_ = s.Close()
		t.Fatal("range over several terms should exceed a limit of 1 term searcher")
	}
	if !strings.Contains(err.Error(), "TooManyTermSearchers") {
		t.Fatalf("got %v, want a TooManyTermSearchers error", err)
	}
	if s != nil {
		t.Fatalf("expected a nil search.Searcher alongside the error, got %T", s)
	}
}

// TestNumericRangeScorelessUnionConcurrent runs the direct union from many
// goroutines on one reader (run with -race), and checks it leaves segment
// postings unchanged and every term searcher it starts finished.
func TestNumericRangeScorelessUnionConcurrent(t *testing.T) {
	idx, cutoff := unionTestIndex(t)
	r, err := idx.Reader()
	if err != nil {
		t.Fatal(err)
	}
	defer r.Close()
	max := numeric.Int64ToFloat64(cutoff)
	yes, no := true, false
	ctx := context.Background()
	scoreless := search.SearcherOptions{Score: "none"}

	// per-term document counts before
	terms := bruteForceTerms(t, r, "date", splitInt64Range(math.MinInt64, math.MaxInt64, 4))
	counts := func() []uint64 {
		rv := make([]uint64, len(terms))
		for i, term := range terms {
			tfr, err := r.TermFieldReader(ctx, term, "date", false, false, false)
			if err != nil {
				t.Fatal(err)
			}
			rv[i] = tfr.Count()
			_ = tfr.Close()
		}
		return rv
	}
	before := counts()
	stats := idx.(*scorch.Scorch).StatsMap()
	open := stats["TotTermSearchersStarted"].(uint64) - stats["TotTermSearchersFinished"].(uint64)

	serial := func() []string {
		s, err := NewNumericRangeSearcher(ctx, r, nil, &max, &yes, &no, "date", 1, scoreless)
		if err != nil {
			t.Error(err)
			return nil
		}
		return externalIDs(t, s, r)
	}
	want := serial()
	var wg sync.WaitGroup
	for g := 0; g < 8; g++ {
		wg.Add(1)
		go func() {
			defer wg.Done()
			for i := 0; i < 50; i++ {
				if got := serial(); !reflect.DeepEqual(got, want) {
					t.Errorf("concurrent run: %d hits, want %d", len(got), len(want))
					return
				}
			}
		}()
	}
	wg.Wait()
	if after := counts(); !reflect.DeepEqual(after, before) {
		t.Errorf("term counts changed: %v -> %v", before, after)
	}
	stats = idx.(*scorch.Scorch).StatsMap()
	if now := stats["TotTermSearchersStarted"].(uint64) - stats["TotTermSearchersFinished"].(uint64); now != open {
		t.Errorf("open term searchers %d -> %d", open, now)
	}
}

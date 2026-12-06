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
	"math/rand"
	"reflect"
	"sort"
	"strconv"
	"testing"

	"github.com/blevesearch/bleve/v2/document"
	"github.com/blevesearch/bleve/v2/index/scorch"
	"github.com/blevesearch/bleve/v2/search"
	index "github.com/blevesearch/bleve_index_api"
)

// TestDisjunctionUnadornedUnion checks the scoreless "disjunction:unadorned"
// optimization against a brute-force union of term postings, for lists
// mixing 1-hit terms, array and bitmap containers, and full containers, on
// several segments with deletions.
func TestDisjunctionUnadornedUnion(t *testing.T) {
	idx, err := scorch.NewScorch(scorch.Name, map[string]interface{}{"path": t.TempDir()},
		index.NewAnalysisQueue(1))
	if err != nil {
		t.Fatal(err)
	}
	if err = idx.Open(); err != nil {
		t.Fatal(err)
	}
	defer idx.Close()

	rng := rand.New(rand.NewSource(11))
	// term -> docs, kept in step with updates and deletions
	docsOf := map[string]map[string]bool{}
	termsOf := map[string][]string{}
	add := func(id string, terms []string) {
		for _, t := range termsOf[id] {
			delete(docsOf[t], id)
		}
		termsOf[id] = terms
		for _, t := range terms {
			if docsOf[t] == nil {
				docsOf[t] = map[string]bool{}
			}
			docsOf[t][id] = true
		}
	}
	docID := 0
	// segment sizes: a large one (bitmap and full containers), small ones
	for _, n := range []int{70000, 900, 300, 40} {
		batch := index.NewBatch()
		for i := 0; i < n; i++ {
			id := strconv.Itoa(docID)
			docID++
			if docID > 1 && rng.Intn(20) == 0 {
				id = strconv.Itoa(rng.Intn(docID - 1)) // an update
			}
			terms := []string{
				"all",                                // every doc: full containers
				"mod" + strconv.Itoa(i%3),            // a third: bitmap containers
				"r" + strconv.Itoa(rng.Intn(40)),     // ~2.5%: array containers
				"u" + strconv.Itoa(docID),            // 1-hit
				"s" + strconv.Itoa(rng.Intn(200000)), // sparse, mostly 1-hit
			}
			doc := document.NewDocument(id)
			for _, term := range terms {
				doc.AddField(document.NewTextFieldWithAnalyzer("k", nil, []byte(term), rangeTestKeywordAnalyzer))
			}
			batch.Update(doc)
			add(id, terms)
		}
		for i := 0; i < n/50; i++ {
			victim := strconv.Itoa(rng.Intn(docID))
			batch.Delete(victim)
			add(victim, nil)
		}
		if err = idx.Batch(batch); err != nil {
			t.Fatal(err)
		}
	}
	r, err := idx.Reader()
	if err != nil {
		t.Fatal(err)
	}
	defer r.Close()

	pick := func(prefix string, n, k int) []string {
		var rv []string
		for i := 0; i < k; i++ {
			rv = append(rv, prefix+strconv.Itoa(rng.Intn(n)))
		}
		return rv
	}
	lists := [][]string{
		{"all", "mod0", "mod1"},
		{"mod0", "mod1", "mod2"},
		{"mod0", "mod2", "r1", "r2", "r3"},
		pick("r", 40, 16),
		pick("u", docID, 16),
		pick("s", 200000, 64),
		append(pick("u", docID, 8), "mod1", "r5", "r6"),
		append(pick("r", 40, 8), pick("u", docID, 8)...),
		{"r1", "r1", "r1", "absent", "u7"},
		{"absent", "u1", "u2"},
	}
	ctx := context.Background()
	opts := search.SearcherOptions{Score: "none"}
	for _, terms := range lists {
		var ss []search.Searcher
		for _, term := range terms {
			s, err := NewTermSearcher(ctx, r, term, "k", 1, opts)
			if err != nil {
				t.Fatal(err)
			}
			ss = append(ss, s)
		}
		started := termSearchersStarted(t, idx)
		ds, err := NewDisjunctionSearcher(ctx, r, ss, 1, opts)
		if err != nil {
			t.Fatal(err)
		}
		if n := termSearchersStarted(t, idx) - started; n != 1 {
			t.Fatalf("%v: %d optimized term searchers started, want 1", terms, n)
		}
		got := externalIDs(t, ds, r)
		sort.Strings(got)

		want := []string{}
		seen := map[string]bool{}
		for _, term := range terms {
			for id := range docsOf[term] {
				if !seen[id] {
					seen[id] = true
					want = append(want, id)
				}
			}
		}
		sort.Strings(want)
		if len(got) == 0 {
			got = []string{}
		}
		if !reflect.DeepEqual(got, want) {
			t.Fatalf("%v: %d hits, want %d", terms, len(got), len(want))
		}
		t.Logf("%d terms: %d hits", len(terms), len(got))
	}
}

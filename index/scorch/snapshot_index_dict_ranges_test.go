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
	"bytes"
	"fmt"
	"math/rand"
	"reflect"
	"sort"
	"testing"

	"github.com/blevesearch/bleve/v2/document"
	index "github.com/blevesearch/bleve_index_api"
)

// A small alphabet makes shared prefixes, equal bytes and endpoint hits
// common.
var rangesTestAlphabet = []byte{0x00, 0x01, 0x20, 0x21, 0x7f, 0x80, 0xff}

func randomRangesKey(rng *rand.Rand, maxLen int) []byte {
	k := make([]byte, rng.Intn(maxLen+1))
	for i := range k {
		k[i] = rangesTestAlphabet[rng.Intn(len(rangesTestAlphabet))]
	}
	return k
}

// randomRanges returns sorted, non-overlapping, inclusive ranges.
func randomRanges(rng *rand.Rand) (starts, ends [][]byte) {
	n := 1 + rng.Intn(6)
	keys := make([][]byte, 0, 2*n)
	seen := map[string]bool{}
	for len(keys) < 2*n {
		k := randomRangesKey(rng, 4)
		if !seen[string(k)] {
			seen[string(k)] = true
			keys = append(keys, k)
		}
	}
	sort.Slice(keys, func(i, j int) bool { return bytes.Compare(keys[i], keys[j]) < 0 })
	for i := 0; i < len(keys); i += 2 {
		starts = append(starts, keys[i])
		end := keys[i+1]
		if rng.Intn(4) == 0 {
			end = keys[i] // single-key range
		}
		ends = append(ends, end)
	}
	return starts, ends
}

func inRangesBruteForce(starts, ends [][]byte, key []byte) bool {
	for k := range starts {
		if bytes.Compare(starts[k], key) <= 0 && bytes.Compare(key, ends[k]) <= 0 {
			return true
		}
	}
	return false
}

func TestRangesAutomaton(t *testing.T) {
	rng := rand.New(rand.NewSource(1))
	for trial := 0; trial < 500; trial++ {
		starts, ends := randomRanges(rng)
		a := newRangesAutomaton(starts, ends)
		keys := append(append([][]byte{}, starts...), ends...)
		for i := 0; i < 300; i++ {
			keys = append(keys, randomRangesKey(rng, 6))
		}
		for _, key := range keys {
			s := a.Start()
			canMatch := a.CanMatch(s)
			always := a.WillAlwaysMatch(s)
			for d, b := range key {
				s = a.Accept(s, b)
				if !canMatch && a.CanMatch(s) {
					t.Fatalf("ranges %x..%x: CanMatch went from false to true on %x[:%d]", starts, ends, key, d+1)
				}
				canMatch = a.CanMatch(s)
				if always && !a.WillAlwaysMatch(s) {
					t.Fatalf("ranges %x..%x: WillAlwaysMatch lost on %x[:%d]", starts, ends, key, d+1)
				}
				always = a.WillAlwaysMatch(s)
			}
			want := inRangesBruteForce(starts, ends, key)
			if got := a.IsMatch(s); got != want {
				t.Fatalf("ranges %x..%x: IsMatch(%x) = %v, want %v", starts, ends, key, got, want)
			}
			if want && !canMatch {
				t.Fatalf("ranges %x..%x: %x matches but CanMatch is false", starts, ends, key)
			}
			if always && !want {
				t.Fatalf("ranges %x..%x: WillAlwaysMatch but %x doesn't match", starts, ends, key)
			}
		}
	}
}

func TestRangesAutomatonAcceptDoesNotAllocate(t *testing.T) {
	a := newRangesAutomaton([][]byte{{0x20, 0x01}, {0x24, 0x00, 0x10}}, [][]byte{{0x20, 0x7f}, {0x24, 0x7f, 0x7f}})
	allocs := testing.AllocsPerRun(100, func() {
		for b := 0; b < 256; b++ {
			s := a.Accept(a.Start(), byte(b))
			_ = a.Accept(s, 0x40)
		}
	})
	if allocs != 0 {
		t.Errorf("Accept allocated %v times per run", allocs)
	}
}

func TestIndexSnapshotFieldDictTermsInRanges(t *testing.T) {
	cfg := CreateConfig("TestIndexSnapshotFieldDictTermsInRanges")
	err := InitTest(cfg)
	if err != nil {
		t.Fatal(err)
	}
	defer func() {
		if err := DestroyTest(cfg); err != nil {
			t.Fatal(err)
		}
	}()
	idx, err := NewScorch(Name, cfg, index.NewAnalysisQueue(1))
	if err != nil {
		t.Fatal(err)
	}
	if err = idx.Open(); err != nil {
		t.Fatal(err)
	}
	defer idx.Close()

	// Three segments; "cat" and "dog" are in more than one.
	for b, words := range [][]string{{"ant", "cat", "dog"}, {"bee", "cat", "eel"}, {"dog", "fox", "cats"}} {
		batch := index.NewBatch()
		for i, w := range words {
			doc := document.NewDocument(fmt.Sprintf("%d-%d", b, i))
			doc.AddField(document.NewTextField("f", nil, []byte(w)))
			batch.Update(doc)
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
	fdc, err := r.(index.IndexReaderContains).FieldDictContains("f")
	if err != nil {
		t.Fatal(err)
	}
	lister := fdc.(*IndexSnapshotFieldDict)

	b := func(ss ...string) [][]byte {
		var rv [][]byte
		for _, s := range ss {
			rv = append(rv, []byte(s))
		}
		return rv
	}
	for _, tc := range []struct {
		starts, ends [][]byte
		want         []string
	}{
		{b("a"), b("z"), []string{"ant", "bee", "cat", "cats", "dog", "eel", "fox"}},
		{b("b", "d"), b("cat", "e"), []string{"bee", "cat", "dog"}},
		{b("cat"), b("cat"), []string{"cat"}},
		{b("cat", "eel"), b("cats", "eel"), []string{"cat", "cats", "eel"}},
		{b("c", "x"), b("a", "y"), nil}, // first range empty, second has no terms
	} {
		got, err := lister.TermsInRanges(tc.starts, tc.ends)
		if err != nil {
			t.Fatal(err)
		}
		var gotS []string
		for _, g := range got {
			gotS = append(gotS, string(g))
		}
		if !reflect.DeepEqual(gotS, tc.want) {
			t.Errorf("ranges %q..%q: got %q, want %q", tc.starts, tc.ends, gotS, tc.want)
		}
	}
	if _, err = lister.TermsInRanges(b("d", "a"), b("e", "b")); err == nil {
		t.Error("expected an error for unsorted ranges")
	}
}

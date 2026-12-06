package scorch

import (
	"context"
	"testing"
	"time"

	"github.com/RoaringBitmap/roaring/v2"
	"github.com/blevesearch/bleve/v2/document"
	index "github.com/blevesearch/bleve_index_api"
	"github.com/blevesearch/vellum"
)

func TestIndexSnapshot_getLevAutomaton(t *testing.T) {
	// Create a dummy IndexSnapshot (parent doesn't matter for this method)
	is := &IndexSnapshot{}

	tests := []struct {
		name        string
		term        string
		fuzziness   uint8
		expectError bool
		errorMsg    string // Optional: check specific error message
	}{
		{
			name:        "fuzziness 1",
			term:        "test",
			fuzziness:   1,
			expectError: false,
		},
		{
			name:        "fuzziness 2",
			term:        "another",
			fuzziness:   2,
			expectError: false,
		},
		{
			name:        "fuzziness 0",
			term:        "zero",
			fuzziness:   0,
			expectError: true,
			errorMsg:    "fuzziness exceeds the max limit",
		},
		{
			name:        "fuzziness 3",
			term:        "three",
			fuzziness:   3,
			expectError: true,
			errorMsg:    "fuzziness exceeds the max limit",
		},
		{
			name:        "empty term fuzziness 1",
			term:        "",
			fuzziness:   1,
			expectError: false,
		},
		{
			name:        "empty term fuzziness 2",
			term:        "",
			fuzziness:   2,
			expectError: false,
		},
	}

	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			gotAutomaton, err := is.getLevAutomaton(tt.term, tt.fuzziness)

			if tt.expectError {
				if err == nil {
					t.Errorf("getLevAutomaton() expected an error but got nil")
				} else if tt.errorMsg != "" && err.Error() != tt.errorMsg {
					t.Errorf("getLevAutomaton() expected error msg %q but got %q", tt.errorMsg, err.Error())
				}
				if gotAutomaton != nil {
					t.Errorf("getLevAutomaton() expected nil automaton on error but got %v", gotAutomaton)
				}
			} else {
				if err != nil {
					t.Errorf("getLevAutomaton() got unexpected error: %v", err)
				}
				if gotAutomaton == nil {
					t.Errorf("getLevAutomaton() expected a valid automaton but got nil")
				}
				// Optional: Check type if needed, though non-nil is usually sufficient
				_, ok := gotAutomaton.(vellum.Automaton)
				if !ok {
					t.Errorf("getLevAutomaton() returned type is not vellum.Automaton")
				}
			}
		})
	}
}

// Add other tests for snapshot_index.go below if needed...

func TestIndexSnapshotFieldLengthStats(t *testing.T) {
	cfg := CreateConfig("TestIndexSnapshotFieldLengthStats")
	err := InitTest(cfg)
	if err != nil {
		t.Fatal(err)
	}
	defer func() {
		err := DestroyTest(cfg)
		if err != nil {
			t.Log(err)
		}
	}()

	analysisQueue := index.NewAnalysisQueue(1)
	idx, err := NewScorch(Name, cfg, analysisQueue)
	if err != nil {
		t.Fatal(err)
	}
	err = idx.Open()
	if err != nil {
		t.Fatalf("error opening index: %v", err)
	}
	defer func() {
		err := idx.Close()
		if err != nil {
			t.Fatal(err)
		}
	}()

	update := func(id, name string) {
		doc := document.NewDocument(id)
		doc.AddField(document.NewTextFieldWithAnalyzer("name", []uint64{}, []byte(name), testAnalyzer))
		err := idx.Update(doc)
		if err != nil {
			t.Fatal(err)
		}
	}
	snapshot := func() *IndexSnapshot {
		r, err := idx.Reader()
		if err != nil {
			t.Fatal(err)
		}
		t.Cleanup(func() { _ = r.Close() })
		return r.(*IndexSnapshot)
	}
	check := func(is *IndexSnapshot, field string, expTokens, expDocs uint64) {
		tokens, docs, err := is.FieldLengthStats(field)
		if err != nil {
			t.Fatal(err)
		}
		if tokens != expTokens || docs != expDocs {
			t.Fatalf("field %s: expected %d tokens in %d docs, got %d in %d",
				field, expTokens, expDocs, tokens, docs)
		}
	}

	update("1", "a b c")
	update("2", "a a")
	check(snapshot(), "name", 5, 2)
	check(snapshot(), "missing", 0, 0)

	update("3", "w x y z")
	is2 := snapshot()
	check(is2, "name", 9, 3)

	// a new snapshot of the same segment, as built by the introducer when a
	// later batch deletes one of its documents, reuses the cached stats
	ss := is2.segment[0]
	// optimize_knn caches vector index sizes in cachedMeta.meta under the
	// bare field name; field length stats live in a separate map
	ss.cachedMeta.store("name", 42)
	tokens, docs, err := ss.FieldLengthStats("name")
	if err != nil {
		t.Fatal(err)
	}
	cachedStats, ok := ss.cachedMeta.fieldLengths.Load("name")
	if !ok {
		t.Fatal("stats not cached")
	}
	next := &SegmentSnapshot{
		id:         ss.id,
		segment:    ss.segment,
		deleted:    roaring.BitmapOf(0),
		cachedMeta: ss.cachedMeta,
	}
	tokens2, docs2, err := next.FieldLengthStats("name")
	if err != nil {
		t.Fatal(err)
	}
	if tokens2 != tokens || docs2 != docs {
		t.Fatalf("expected %d tokens in %d docs, got %d in %d", tokens, docs, tokens2, docs2)
	}
	if v, _ := next.cachedMeta.fieldLengths.Load("name"); v != cachedStats {
		t.Fatal("stats were recomputed")
	}
	if v, ok := ss.cachedMeta.load("name"); !ok || v != 42 {
		t.Fatalf("cachedMeta.meta entry clobbered: %v", v)
	}

	// like Lucene, a deleted document counts until a merge drops it
	err = idx.Delete("1")
	if err != nil {
		t.Fatal(err)
	}
	is3 := snapshot()
	stillPresent := false
	for _, s := range is3.segment {
		if s.deleted != nil && !s.deleted.IsEmpty() {
			stillPresent = true
		}
	}
	if stillPresent {
		check(is3, "name", 9, 3)
	} else {
		check(is3, "name", 6, 2)
	}
}

func TestFieldLengthStatsWarmup(t *testing.T) {
	cfg := CreateConfig("TestFieldLengthStatsWarmup")
	err := InitTest(cfg)
	if err != nil {
		t.Fatal(err)
	}
	defer func() {
		err := DestroyTest(cfg)
		if err != nil {
			t.Log(err)
		}
	}()

	analysisQueue := index.NewAnalysisQueue(1)
	idx, err := NewScorch(Name, cfg, analysisQueue)
	if err != nil {
		t.Fatal(err)
	}
	err = idx.Open()
	if err != nil {
		t.Fatalf("error opening index: %v", err)
	}
	defer func() {
		err := idx.Close()
		if err != nil {
			t.Fatal(err)
		}
	}()
	s := idx.(*Scorch)

	update := func(id, name, desc string) {
		doc := document.NewDocument(id)
		doc.AddField(document.NewTextFieldWithAnalyzer("name", []uint64{}, []byte(name), testAnalyzer))
		doc.AddField(document.NewTextFieldWithAnalyzer("desc", []uint64{}, []byte(desc), testAnalyzer))
		err := idx.Update(doc)
		if err != nil {
			t.Fatal(err)
		}
	}
	// waits until every segment of the root has field's stats, computed
	// in the background (nothing in this test asks for them directly)
	waitWarm := func(field string) {
		deadline := time.Now().Add(10 * time.Second)
		for {
			s.rootLock.RLock()
			root := s.root
			root.AddRef()
			s.rootLock.RUnlock()
			ready := true
			for _, ss := range root.segment {
				ready = ready && ss.fieldLengthStatsReady(field)
			}
			_ = root.DecRef()
			if ready {
				return
			}
			if time.Now().After(deadline) {
				t.Fatalf("field %s: segments not warmed", field)
			}
			time.Sleep(5 * time.Millisecond)
		}
	}
	check := func(field string, expTokens, expDocs uint64) {
		r, err := idx.Reader()
		if err != nil {
			t.Fatal(err)
		}
		defer func() { _ = r.Close() }()
		tokens, docs, err := r.(*IndexSnapshot).FieldLengthStats(field)
		if err != nil {
			t.Fatal(err)
		}
		if tokens != expTokens || docs != expDocs {
			t.Fatalf("field %s: expected %d tokens in %d docs, got %d in %d",
				field, expTokens, expDocs, tokens, docs)
		}
	}

	// declared up front: segments are warmed as they are introduced
	s.WarmFieldLengthStats([]string{"name"})
	update("1", "a b c", "x")
	update("2", "a a", "x y")
	waitWarm("name")
	check("name", 5, 2)

	// a field first asked for by a query is warmed from then on
	check("desc", 3, 2)
	update("3", "d", "x y z")
	waitWarm("desc")
	waitWarm("name")
	check("desc", 6, 3)

	// merged segments are warmed too
	err = s.ForceMerge(context.Background(), nil)
	if err != nil {
		t.Fatal(err)
	}
	waitWarm("name")
	waitWarm("desc")
	check("name", 6, 3)
	check("desc", 6, 3)
}

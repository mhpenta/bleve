package scorch

import (
	"bytes"
	"fmt"
	"math"
	"path/filepath"
	"sync/atomic"
	"testing"

	"github.com/blevesearch/bleve/v2/document"
	index "github.com/blevesearch/bleve_index_api"
)

func TestDocumentForSearchHitIdentity(t *testing.T) {
	cfg := map[string]interface{}{"path": filepath.Join(t.TempDir(), "index")}
	queue := index.NewAnalysisQueue(1)
	defer queue.Close()
	idx, err := NewScorch(Name, cfg, queue)
	if err != nil {
		t.Fatal(err)
	}
	if err := idx.Open(); err != nil {
		t.Fatal(err)
	}
	defer idx.Close()
	update := func(id, text string) {
		t.Helper()
		doc := document.NewDocument(id)
		doc.AddField(document.NewTextFieldWithIndexingOptions("value", nil, []byte(text), index.StoreField|index.IndexField))
		if err := idx.Update(doc); err != nil {
			t.Fatal(err)
		}
	}
	snapshot := func() *IndexSnapshot {
		t.Helper()
		r, err := idx.Reader()
		if err != nil {
			t.Fatal(err)
		}
		return r.(*IndexSnapshot)
	}
	value := func(r *IndexSnapshot, id string, hint index.IndexInternalID) string {
		t.Helper()
		doc, err := r.DocumentForSearchHit(id, hint)
		if err != nil {
			t.Fatal(err)
		}
		if doc == nil {
			return ""
		}
		var val string
		doc.VisitFields(func(f index.Field) {
			if f.Name() == "value" {
				val = string(f.Value())
			}
		})
		return val
	}
	empty := snapshot()
	if got := value(empty, "a", index.NewIndexInternalID(nil, 0)); got != "" {
		t.Fatalf("empty snapshot returned %q", got)
	}
	empty.Close()
	update("a", "first")
	update("b", "second")
	old := snapshot()
	defer old.Close()
	a, err := old.InternalID("a")
	if err != nil {
		t.Fatal(err)
	}
	b, err := old.InternalID("b")
	if err != nil || bytes.Equal(a, b) {
		t.Fatalf("internal ID for b: %v", err)
	}
	lookups := atomic.LoadUint64(&old.parent.stats.TotTermSearchersStarted)
	if got := value(old, "a", a); got != "first" {
		t.Fatalf("matching internal ID returned %q", got)
	}
	if atomic.LoadUint64(&old.parent.stats.TotTermSearchersStarted) != lookups {
		t.Fatal("matching internal ID opened a term reader")
	}
	outside := index.NewIndexInternalID(nil, math.MaxUint64)
	for _, hint := range []index.IndexInternalID{b, nil, {1}, outside} {
		if got := value(old, "a", hint); got != "first" {
			t.Fatalf("hint %x returned %q", hint, got)
		}
	}
	if got := value(old, "missing", a); got != "" {
		t.Fatalf("unexpected missing document %q", got)
	}
	// The ordinary _id lookup also respects field-index updates.
	masked := &IndexSnapshot{
		parent: old.parent, segment: old.segment, offsets: old.offsets,
		updatedFields: map[string]*index.UpdateFieldInfo{"_id": {Index: true}},
	}
	if got := value(masked, "a", a); got != "" {
		t.Fatalf("hit with a masked _id returned %q", got)
	}
	update("a", "updated")
	if err := idx.Delete("b"); err != nil {
		t.Fatal(err)
	}
	current := snapshot()
	defer current.Close()
	if got := value(current, "a", a); got != "updated" {
		t.Fatalf("stale hint returned %q", got)
	}
	if got := value(current, "b", b); got != "" {
		t.Fatalf("deleted hit returned %q", got)
	}
	if got := value(old, "a", a); got != "first" {
		t.Fatalf("old snapshot returned %q", got)
	}
}

func BenchmarkStoredHitLookup(b *testing.B) {
	for _, segmentCount := range []int{1, 23} {
		b.Run(fmt.Sprintf("Segments%d", segmentCount), func(b *testing.B) {
			// An in-memory Scorch index keeps one segment per batch.
			queue := index.NewAnalysisQueue(1)
			defer queue.Close()
			idx, err := NewScorch(Name, map[string]interface{}{"path": ""}, queue)
			if err != nil {
				b.Fatal(err)
			}
			if err := idx.Open(); err != nil {
				b.Fatal(err)
			}
			defer idx.Close()
			var ids []string
			for i := 0; i < segmentCount; i++ {
				batch := index.NewBatch()
				for j := 0; j < 32; j++ {
					id := fmt.Sprintf("hit-%d-%d", i, j)
					doc := document.NewDocument(id)
					doc.AddField(document.NewTextFieldWithIndexingOptions("value", nil, []byte(id), index.StoreField))
					batch.Update(doc)
					ids = append(ids, id)
				}
				if err := idx.Batch(batch); err != nil {
					b.Fatal(err)
				}
			}
			reader, err := idx.Reader()
			if err != nil {
				b.Fatal(err)
			}
			defer reader.Close()
			snap := reader.(*IndexSnapshot)
			if len(snap.segment) != segmentCount {
				b.Fatalf("expected %d segments, got %d", segmentCount, len(snap.segment))
			}
			hints := make([]index.IndexInternalID, len(ids))
			for i, id := range ids {
				hints[i], err = snap.InternalID(id)
				if err != nil || hints[i] == nil {
					b.Fatalf("lookup %q: %v", id, err)
				}
			}
			for _, method := range []struct {
				name string
				load func(int) (index.Document, error)
			}{
				{"ExternalID", func(i int) (index.Document, error) { return snap.Document(ids[i]) }},
				{"SearchHit", func(i int) (index.Document, error) { return snap.DocumentForSearchHit(ids[i], hints[i]) }},
			} {
				b.Run(method.name, func(b *testing.B) {
					b.ReportAllocs()
					for i := 0; i < b.N; i++ {
						doc, err := method.load(i % len(ids))
						if err != nil || doc == nil {
							b.Fatalf("load hit: %v", err)
						}
					}
				})
			}
		})
	}
}

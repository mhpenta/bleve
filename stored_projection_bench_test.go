package bleve

import (
	"fmt"
	"path/filepath"
	"strings"
	"testing"

	"github.com/blevesearch/bleve/v2/index/scorch"
	"github.com/blevesearch/bleve/v2/search"
)

// Compare loading one stored field with loading the same document in full.
func BenchmarkStoredFieldProjection(b *testing.B) {
	m := NewIndexMapping()
	m.StoreDynamic = true
	idx, err := NewUsing(filepath.Join(b.TempDir(), "index"), m, scorch.Name, Config.DefaultKVStore, nil)
	if err != nil {
		b.Fatal(err)
	}
	defer idx.Close()
	source := map[string]interface{}{
		"source": strings.Repeat("sample stored text ", 160),
		"body":   strings.Repeat("sample stored text ", 100),
	}
	for i := 0; i < 12; i++ {
		source[fmt.Sprintf("metadata%d", i)] = i
	}
	if err := idx.Index("a", source); err != nil {
		b.Fatal(err)
	}
	advanced, err := idx.Advanced()
	if err != nil {
		b.Fatal(err)
	}
	r, err := advanced.Reader()
	if err != nil {
		b.Fatal(err)
	}
	defer r.Close()
	id, err := r.InternalID("a")
	if err != nil || len(id) == 0 {
		b.Fatalf("lookup: %x, %v", id, err)
	}
	for _, tc := range []struct {
		name  string
		field string
		want  int
	}{{"OneField", "source", 1}, {"AllFields", "*", len(source)}} {
		b.Run(tc.name, func(b *testing.B) {
			req := &SearchRequest{Fields: []string{tc.field}}
			b.ReportAllocs()
			for b.Loop() {
				hit := &search.DocumentMatch{ID: "a", IndexInternalID: id}
				if err, _ := LoadAndHighlightFields(hit, req, "", r, nil); err != nil || len(hit.Fields) != tc.want {
					b.Fatalf("loaded %d fields: %v", len(hit.Fields), err)
				}
			}
		})
	}
}

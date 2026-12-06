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

package bleve

import (
	"sort"
	"strings"

	"github.com/blevesearch/bleve/v2/mapping"
	index "github.com/blevesearch/bleve_index_api"
)

// bm25FieldLengthWarmer is implemented by indexes (scorch) that can compute
// BM25 field length statistics in the background.
type bm25FieldLengthWarmer interface {
	WarmFieldLengthStats(fields []string)
}

// warmBM25FieldStats asks a BM25 index to compute, in the background, the
// field length statistics of the default search field and of the text
// fields named in the mapping, so that queries need not compute them.
// Fields that exist only through dynamic mapping are registered by the
// index when they are first queried.
func warmBM25FieldStats(i index.Index, m mapping.IndexMapping) {
	w, ok := i.(bm25FieldLengthWarmer)
	if !ok || !isBM25Enabled(m) {
		return
	}
	im := m.(*mapping.IndexMappingImpl)
	fields := bm25TextFields(im)
	if len(fields) > 0 {
		w.WarmFieldLengthStats(fields)
	}
}

// bm25TextFields returns the default search field and the names of the
// indexed text fields declared in the mapping.
func bm25TextFields(im *mapping.IndexMappingImpl) []string {
	set := make(map[string]struct{})
	if im.DefaultField != "" {
		set[im.DefaultField] = struct{}{}
	}
	var walk func(dm *mapping.DocumentMapping, path []string)
	walk = func(dm *mapping.DocumentMapping, path []string) {
		if dm == nil || !dm.Enabled {
			return
		}
		for _, fm := range dm.Fields {
			if fm.Type != "text" || !fm.Index {
				continue
			}
			name := strings.Join(path, ".")
			if fm.Name != "" {
				if len(path) > 1 {
					name = strings.Join(path[:len(path)-1], ".") + "." + fm.Name
				} else {
					name = fm.Name
				}
			}
			if name != "" {
				set[name] = struct{}{}
			}
		}
		for property, sub := range dm.Properties {
			walk(sub, append(path[:len(path):len(path)], property))
		}
	}
	walk(im.DefaultMapping, nil)
	for _, dm := range im.TypeMapping {
		walk(dm, nil)
	}
	rv := make([]string, 0, len(set))
	for field := range set {
		rv = append(rv, field)
	}
	sort.Strings(rv)
	return rv
}

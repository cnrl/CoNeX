// Catalog-level test of the published set (first public release).
//
// The site publishes only the catalogs named in atlas/catalog/index.json
// ("catalogs"), minus plates with "hidden": true; "later" catalogs are not
// loaded. This test pins the published set to the eleven approved plates, in
// the order the atlas shows them, and checks that nothing a visitor can reach
// links to a hidden plate.

import test from 'node:test';
import assert from 'node:assert/strict';
import { readFileSync, readdirSync } from 'node:fs';
import { dirname, join } from 'node:path';
import { fileURLToPath } from 'node:url';

const here = dirname(fileURLToPath(import.meta.url));
const CATALOG_DIR = join(here, '..', 'atlas', 'catalog');
const SITE_DIR = join(here, '..');
const PLATES_DIR = join(SITE_DIR, 'assets', 'plates');

// The approved first release, in atlas order (catalog order, then plate order).
const EXPECTED_VISIBLE = [
  'neuron-lif', 'neuron-elif', 'neuron-aelif', 'neuron-hh', 'neuron-fi', 'neuron-homeostasis',
  'enc-poisson', 'syn-stdp', 'syn-istdp', 'syn-rstdp', 'syn-connections',
];

// Load the catalogs exactly the way site/assets/js/catalog.js does: the
// "catalogs" list from index.json, hidden plates dropped, groups sorted by
// "order".
function publishedCatalogs() {
  const index = JSON.parse(readFileSync(join(CATALOG_DIR, 'index.json'), 'utf8'));
  const names = Array.isArray(index.catalogs) && index.catalogs.length
    ? index.catalogs
    : ['neurons', 'plasticity', 'htm', 'tbt'];
  const files = [];
  for (const name of names) {
    try {
      files.push(JSON.parse(readFileSync(join(CATALOG_DIR, `${name}.json`), 'utf8')));
    } catch {
      // a missing catalog file is skipped, like fetchCatalog in catalog.js
    }
  }
  const groups = new Map();
  for (const f of files) {
    if (!groups.has(f.area)) {
      groups.set(f.area, { area: f.area, title: f.title, order: f.order, plates: [] });
    }
    groups.get(f.area).plates.push(...(f.plates || []).filter((p) => !p.hidden));
  }
  return [...groups.values()].sort((a, b) => (a.order || 0) - (b.order || 0));
}

function publishedIds() {
  return publishedCatalogs().flatMap((c) => c.plates.map((p) => p.id));
}

test('the published set is exactly the eleven approved plates, in atlas order', () => {
  assert.deepEqual(publishedIds(), EXPECTED_VISIBLE);
});

test('index.json keeps the later catalogs in "later", not in "catalogs"', () => {
  const index = JSON.parse(readFileSync(join(CATALOG_DIR, 'index.json'), 'utf8'));
  assert.deepEqual(index.later, ['htm', 'tbt', 'learning', 'learning-numenta']);
  for (const name of index.later) {
    assert.ok(!index.catalogs.includes(name), `${name} is in "catalogs" but should be in "later"`);
  }
});

test('the start-here list is a subset of the published plates, in that order', () => {
  const index = JSON.parse(readFileSync(join(CATALOG_DIR, 'index.json'), 'utf8'));
  const pub = publishedIds();
  assert.ok(Array.isArray(index.start_here) && index.start_here.length > 0,
    'index.json has no start_here list');
  for (const id of index.start_here) {
    assert.ok(pub.includes(id), `start_here id ${id} is not published`);
  }
  // the list must appear in the same relative order as the atlas
  const pos = index.start_here.map((id) => pub.indexOf(id));
  assert.deepEqual(pos, [...pos].sort((a, b) => a - b), 'start_here order differs from atlas order');
});

// Every plate id that exists as a file but is not published is "hidden"
// (hidden flag or in a later catalog). Nothing else may be left behind.
function allCatalogIds() {
  const ids = new Set();
  for (const f of readdirSync(CATALOG_DIR)) {
    if (!f.endsWith('.json') || f === 'index.json') continue;
    const file = JSON.parse(readFileSync(join(CATALOG_DIR, f), 'utf8'));
    for (const p of file.plates || []) ids.add(p.id);
  }
  return ids;
}

test('every catalog plate (published or hidden) keeps its plate file', () => {
  for (const id of allCatalogIds()) {
    assert.ok(
      readFileSync(join(PLATES_DIR, `${id}.js`), 'utf8').length > 0,
      `catalog plate ${id} has no plate file assets/plates/${id}.js`,
    );
  }
});

// No page a visitor can reach may link to a hidden plate id. The dynamic
// link builders (atlas grid, search, jump row, rules table, pager, start-here)
// build links only from the published catalogs, so the static sources are the
// thing to scan: any hardcoded plate link in the HTML must be published.
const HIDDEN_IDS = [...allCatalogIds()].filter((id) => !publishedIds().includes(id));

test('no visible page links to a hidden plate id', () => {
  assert.ok(HIDDEN_IDS.length > 0, 'expected some hidden plates (test would be vacuous)');
  const pages = [
    join(SITE_DIR, 'index.html'),
    join(SITE_DIR, 'atlas', 'index.html'),
    join(SITE_DIR, 'atlas', 'plate.html'),
  ];
  for (const page of pages) {
    const src = readFileSync(page, 'utf8');
    for (const id of HIDDEN_IDS) {
      assert.ok(!src.includes(`id=${id}`), `${page} links to hidden plate ${id}`);
      assert.ok(!src.includes(`plates/${id}.js`), `${page} imports hidden plate ${id}`);
    }
  }
});

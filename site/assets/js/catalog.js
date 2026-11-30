// Loads the area catalogs listed in catalog/index.json. A missing file is
// skipped (other workers are still building them). Several files may share one
// "area" (e.g. learning.json and learning-numenta.json); their plates are
// grouped under a single area, whose title and order come from the first file
// that defines them.
//
// Publishing: only the catalogs named in "catalogs" are published; "later"
// lists areas that come back in a later release. A plate with "hidden": true
// stays in its catalog file but is not published.

async function fetchCatalog(name) {
  try {
    // pages live in site/atlas/, so the catalog dir is relative to them
    const res = await fetch(`catalog/${name}.json`, { cache: 'no-store' });
    if (!res.ok) return null;
    return await res.json();
  } catch {
    return null;
  }
}

export async function loadCatalogIndex() {
  try {
    const res = await fetch('catalog/index.json', { cache: 'no-store' });
    if (res.ok) return await res.json();
  } catch {}
  return null;
}

// Catalog names to load: the published ones, plus "later" when `withLater` is
// set (plate.html uses it to tell "not published yet" from "unknown id").
async function catalogNames(withLater) {
  const index = await loadCatalogIndex();
  let names = index && Array.isArray(index.catalogs) ? index.catalogs : null;
  if (!names || !names.length) {
    // fall back to the known areas if the index is missing
    names = ['neurons', 'plasticity', 'htm', 'tbt'];
  }
  if (withLater && index && Array.isArray(index.later)) {
    for (const n of index.later) if (!names.includes(n)) names.push(n);
  }
  return names;
}

async function loadFiles(withLater) {
  const names = await catalogNames(withLater);
  return (await Promise.all(names.map(fetchCatalog))).filter(Boolean);
}

export async function loadCatalogs() {
  const files = await loadFiles(false);

  // Group plates by the "area" field; keep first-seen order and title.
  // Hidden plates stay in the file but are not published.
  const groups = new Map();
  for (const f of files) {
    const area = f.area;
    if (!groups.has(area)) {
      groups.set(area, { area, title: f.title, order: f.order, plates: [] });
    }
    groups.get(area).plates.push(...(f.plates || []).filter((p) => !p.hidden));
  }

  return [...groups.values()].sort((a, b) => (a.order || 0) - (b.order || 0));
}

// Every plate in the published and "later" catalogs, hidden or not, with its
// area. plate.html uses it to show "not published yet" for hidden plates.
export async function loadAllPlates() {
  const files = await loadFiles(true);
  const out = [];
  for (const f of files) {
    for (const p of f.plates || []) {
      out.push({ ...p, area: f.area, areaTitle: f.title });
    }
  }
  return out;
}

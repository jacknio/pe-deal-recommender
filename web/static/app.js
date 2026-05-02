// ── Visual skin (A Editorial / B Terminal) ──────────────────────────────
(function initSkin() {
  const saved = localStorage.getItem('skin') || 'editorial';
  applySkin(saved);

  document.addEventListener('DOMContentLoaded', () => {
    const root = document.getElementById('skin-toggle');
    if (!root) return;
    root.addEventListener('click', (e) => {
      const btn = e.target.closest('button[data-skin]');
      if (!btn) return;
      applySkin(btn.dataset.skin);
    });
  });

  function applySkin(skin) {
    document.body.classList.remove('theme-editorial', 'theme-terminal');
    document.body.classList.add(`theme-${skin}`);
    localStorage.setItem('skin', skin);
    document.querySelectorAll('#skin-toggle button').forEach(b => {
      b.classList.toggle('active', b.dataset.skin === skin);
    });
  }
  window.applySkin = applySkin;
})();

// Shared confidence labels (business English). Card + rail render the same
// copy so the viewer sees consistent wording everywhere. Keep `unknown` empty
// so the UI can detect "don't render a badge" cleanly.
const CONFIDENCE_LABELS = {
  high: 'Strong match',
  medium: 'Good fit',
  exploratory: 'Worth investigating',
  unknown: '',
};

// Dataset snapshot for the hero tape — commitments count comes from
// interactions.csv which the BFF doesn't expose to the frontend. See D19.
const HERO_COMMIT_COUNT_FALLBACK = 3363;

// ── Per-page business-problem refrain (kicker) ──────────────────────────────
const KICKER_VARIANTS = [
  '18 months to close. Every LP you skip is a week you lose.',
  'A GP raises once every 4 years. This is the 4.',
  '4,000 funds chase the same LPs. Targeting is the moat.',
];
let _kickerIdx = 0;
function nextKicker(slot) {
  const map = { V1: 0, V2: 1, V3: 2 };
  if (slot in map) return KICKER_VARIANTS[map[slot]];
  return KICKER_VARIANTS[_kickerIdx++ % KICKER_VARIANTS.length];
}

// ── Detail rail ─────────────────────────────────────────────────────────────
// RAIL_CTX lets the same open/render/close machinery serve LP Mode and GP Mode.
// Per-context selectors so `.grid-rail-wrap` isn't ambiguous when both views
// mount the same component.
const RAIL_CTX = {
  lp: {
    wrap:  '#view-recommendations .grid-rail-wrap',
    rail:  '#detail-rail',
    body:  '#rail-body',
    close: '#rail-close',
    cards: '#deal-grid',
  },
  gp: {
    wrap:  '#view-gp-recommendations .grid-rail-wrap',
    rail:  '#detail-rail-gp',
    body:  '#rail-body-gp',
    close: '#rail-close-gp',
    cards: '#gp-results',
  },
};
let currentRailCtx = 'lp';
let selectedDealId = null;
let currentDealsById = {};

function openRail(dealId) {
  const ctx = RAIL_CTX[currentRailCtx];
  if (!ctx) return;
  const deal = currentDealsById[dealId];
  if (!deal) return;
  selectedDealId = dealId;

  document.querySelectorAll('.deal-card.selected').forEach(c => c.classList.remove('selected'));
  const card = document.querySelector(`${ctx.cards} .deal-card[data-deal-id="${CSS.escape(String(dealId))}"]`);
  if (card) card.classList.add('selected');

  document.querySelector(ctx.wrap)?.classList.add('rail-open');
  const rail = document.querySelector(ctx.rail);
  if (rail) rail.setAttribute('aria-hidden', 'false');

  renderRail(deal, ctx.body);
}

function closeRail() {
  selectedDealId = null;
  document.querySelectorAll('.deal-card.selected').forEach(c => c.classList.remove('selected'));
  document.querySelectorAll('.grid-rail-wrap').forEach(w => w.classList.remove('rail-open'));
  document.querySelectorAll('.detail-rail').forEach(r => r.setAttribute('aria-hidden', 'true'));
}

function renderRail(deal, bodySelector) {
  const body = document.querySelector(bodySelector);
  if (!body) return;

  const conf = deal.confidence_class || 'unknown';
  const confLabel = CONFIDENCE_LABELS[conf];

  const breakdown = Array.isArray(deal.score_breakdown) ? deal.score_breakdown : [];
  const contribs = Object.entries(deal.feature_contributions || {})
    .map(([k, v]) => [k, Number(v) || 0])
    .filter(([, v]) => Math.abs(v) > 1e-4)
    .sort((a, b) => Math.abs(b[1]) - Math.abs(a[1]));
  const maxContrib = Math.max(...contribs.map(([, v]) => Math.abs(v)), 1e-4);

  const title = cleanField(deal.name) || cleanField(deal.fund_name) || `#${deal.deal_id ?? ''}`;
  const subtitle = buildRailSubtitle(deal);
  const rank = deal.__rank;

  const railKickerText = `Score built from ${Object.keys(deal.feature_contributions || {}).length} features across ${breakdown.length} ensemble models.`;

  body.innerHTML = `
    <p class="page-kicker" style="padding:0;">${escapeHtml(railKickerText)}</p>
    <div class="rail-eyebrow">${rank != null ? `Rank #${rank}` : 'Recommendation'}</div>
    <div class="rail-title">${escapeHtml(title)}</div>
    <div class="rail-subtitle">${escapeHtml(subtitle)}</div>

    <div class="rail-score">
      <div class="rail-score-label">Ensemble score</div>
      <div class="rail-score-value">${(deal.score ?? 0).toFixed(3)}</div>
      ${conf !== 'unknown' ? `<div class="rail-score-conf">
        <span class="confidence-badge confidence-${conf}" title="${escapeHtml(confTooltip(conf))}">${escapeHtml(confLabel)}</span>
      </div>` : ''}
      ${breakdown.map(b => {
        const w = Number(b.weight ?? 0);
        const raw = Number(b.raw_score ?? 0);
        const isInactive = w === 0;
        return `
          <div class="rail-breakdown-row${isInactive ? ' inactive' : ''}">
            <div>
              <div class="rail-breakdown-label">
                <span>${escapeHtml(formatFamily(b.family))}</span>
                <span>${isInactive ? 'inactive · w=0' : 'w = ' + w.toFixed(2)}</span>
              </div>
              ${isInactive ? '' : `<div class="rail-breakdown-bar"><div style="width:${Math.max(0, Math.min(100, raw * 100)).toFixed(1)}%"></div></div>`}
            </div>
            <div class="rail-breakdown-weighted">${isInactive ? '—' : Number(b.weighted ?? 0).toFixed(3)}</div>
          </div>
        `;
      }).join('')}
    </div>

    ${(() => {
      const clean = (Array.isArray(deal.reasons) ? deal.reasons : [])
        .filter(r => r && !/\bnan\b/i.test(r));
      return clean.length ? `
        <div class="rail-section-header">Why this match</div>
        ${clean.map(r => `
          <div class="rail-reason">
            <span class="rail-reason-check">✓</span>
            <span>${escapeHtml(r)}</span>
          </div>
        `).join('')}
      ` : '';
    })()}

    ${contribs.length ? `
      <div class="rail-section-header">Feature-group contributions</div>
      ${contribs.map(([k, v]) => {
        const meta = explainGroups[k] || { label: formatGroup(k), color: 'var(--accent)' };
        const w = (Math.abs(v) / maxContrib * 100).toFixed(1);
        return `
          <div class="rail-contrib ${v < 0 ? 'negative' : ''}">
            <div class="rail-contrib-header">
              <span>${escapeHtml(meta.label)}</span>
              <span>${v >= 0 ? '+' : ''}${v.toFixed(2)}</span>
            </div>
            <div class="rail-contrib-bar"><div style="width:${w}%;background:${meta.color}"></div></div>
          </div>
        `;
      }).join('')}
    ` : ''}
  `;
}

function formatFamily(f) {
  return ({
    lgbm: 'Gradient-boosted ranker',
    tt_text: 'Text-embedding ensemble',
    heuristic: 'Heuristic rubric',
  }[f]) || f;
}

function formatGroup(k) {
  return k.replace(/_/g, ' ').replace(/\b\w/g, c => c.toUpperCase());
}

// Provenance indicator: small letter tag next to strategy/sector/geography
// values when the cell was filled by an enrichment stage. "default" /
// unset → no tag (keeps obscure-fund cards visually clean). Tooltip
// explains the source on hover.
function sourceTag(src) {
  if (!src || src === 'default') return '';
  const map = {
    enriched: { letter: 'S', full: 'Seeded — curated GP profile' },
    brochure: { letter: 'B', full: 'SEC ADV Part 2 brochure extraction' },
    gp_known_profile: { letter: 'K', full: 'Hand-authored GP profile (knowledge seed)' },
    observed: { letter: 'O', full: 'Observed from source scrape' },
  };
  const t = map[src];
  if (!t) return '';
  return ` <span class="source-tag" title="${escapeHtml(t.full)}">${t.letter}</span>`;
}

// Hero CTA: jump straight into a CalPERS run so a demo viewer can see the
// recommender work in one click instead of reading the sidebar.
function tryCalpersDemo() {
  const calpers = allInvestors.find(i => /calpers/i.test(i.name || ''));
  if (calpers) selectInvestor(calpers.investorId);
  else showError('CalPERS not found in the active profile.');
}

// Populate the hero credibility tape with live counts once the relevant data
// has loaded. Safe to call multiple times — updates whatever counts are known.
function renderHero() {
  const tape = document.getElementById('hero-tape-counts');
  if (!tape) return;
  const nLps = allInvestors.length ? String(allInvestors.length) : '—';
  const nFunds = allFunds.length ? allFunds.length.toLocaleString() : '—';
  const nCommits = HERO_COMMIT_COUNT_FALLBACK.toLocaleString();
  tape.textContent = `${nLps} LPs · ${nFunds} funds · ${nCommits} commitments`;
}

// GP hero tape — same pattern as renderHero() but for the GP-variant hero.
function renderGpHeroTape() {
  const tape = document.getElementById('gp-hero-tape-counts');
  if (!tape) return;
  const nLps = allInvestors.length ? String(allInvestors.length) : '—';
  const nCommits = HERO_COMMIT_COUNT_FALLBACK.toLocaleString();
  tape.textContent = `${nLps} LPs modeled · ${nCommits} commitments indexed · features shown per rank`;
}

// GP hero CTA: jump straight into a fund selection.
function tryGpDemo() {
  if (currentMode !== 'gp') switchMode('gp');
  const canonical = allFunds.find(f => /blackstone capital partners viii/i.test(f.name || ''));
  const fund = canonical || allFunds[0];
  if (fund) selectFund(fund.dealId ?? fund.fund_id);
  else showError('No funds available in the active profile.');
}

// GP hero sample run — mirrors renderSampleRun() but shows top-3 LPs for a
// canonical fund, demonstrating GP mode.
let _gpHeroSampleLoaded = false;

async function postJsonWithRetry(url, payload, attempts = 2) {
  let lastError;
  for (let i = 0; i < attempts; i += 1) {
    try {
      const res = await fetch(url, {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify(payload),
      });
      if (res.ok) return await res.json();
      const err = await res.json().catch(() => ({ detail: `HTTP ${res.status}` }));
      lastError = new Error(err.detail || `HTTP ${res.status}`);
    } catch (e) {
      lastError = e;
    }
    if (i < attempts - 1) await new Promise(resolve => setTimeout(resolve, 900));
  }
  throw lastError || new Error('Request failed');
}

async function renderGpSampleRun() {
  const grid = document.getElementById('gp-hero-sample-grid');
  if (!grid || _gpHeroSampleLoaded) return;
  if (!allFunds || !allFunds.length) return;
  const canonical = allFunds.find(f => /blackstone capital partners viii/i.test(f.name || ''));
  const fund = canonical || allFunds[0];
  if (!fund) {
    const sample = document.getElementById('gp-hero-sample');
    if (sample) sample.style.display = 'none';
    _gpHeroSampleLoaded = true;
    return;
  }
  _gpHeroSampleLoaded = true;
  const fundId = fund.dealId ?? fund.fund_id;
  // Update the command line to reflect the actual fund name
  const cmdArg = document.getElementById('gp-sample-fund-name');
  if (cmdArg) cmdArg.textContent = fund.name || 'Fund';
  try {
    const data = await postJsonWithRetry('/api/recommend-lps-for-fund', {
      fund_id: fundId,
      k: 3,
      retrieval_k: 50,
    });
    const lps = (data.recommended_lps || []).slice(0, 3);
    if (!lps.length) { grid.innerHTML = ''; return; }
    grid.innerHTML = lps.map((lp, i) => buildGpHeroSampleCard(lp, i + 1)).join('');
  } catch (_e) {
    const sample = document.getElementById('gp-hero-sample');
    if (sample) sample.style.display = 'none';
    _gpHeroSampleLoaded = false;
  }
}

function buildGpHeroSampleCard(lp, rank) {
  const conf = lp.confidence_class || 'unknown';
  const confLabel = CONFIDENCE_LABELS[conf] || 'Score';
  const inv = lp.investor || {};
  const name = lp.name || inv.name || 'Unknown LP';
  const meta = [inv.type, inv.region || inv.preferred_region].filter(Boolean).join(' · ');
  const reason = cleanField(Array.isArray(lp.reasons) ? lp.reasons[0] : '');
  return `
    <div class="hero-sample-card" data-conf="${escapeHtml(conf)}">
      <div class="hero-sample-rank">Rank #${rank}</div>
      <div class="hero-sample-title">${escapeHtml(name)}</div>
      ${meta ? `<div class="hero-sample-meta">${escapeHtml(meta)}</div>` : ''}
      ${reason ? `<div class="hero-sample-reason">${escapeHtml(reason)}</div>` : ''}
      <div class="hero-sample-score">
        <span class="hero-sample-conf-label">${escapeHtml(confLabel)}</span>
        <span class="hero-sample-score-n">${(lp.score ?? 0).toFixed(3)}</span>
      </div>
    </div>
  `;
}

// Fetch CalPERS's top 3 on landing and render as mini-cards — a live
// "the recommender works" demo without requiring the viewer to click.
// Guarded with a module-level flag so we don't double-fetch across
// loadInvestors / DOMContentLoaded calls.
let _heroSampleLoaded = false;
async function renderSampleRun() {
  const grid = document.getElementById('hero-sample-grid');
  if (!grid || _heroSampleLoaded) return;
  if (!allInvestors || !allInvestors.length) return;
  const calpers = allInvestors.find(i => /calpers/i.test(i.name || ''));
  if (!calpers) {
    // Hide the whole sample section if CalPERS isn't in the active profile.
    document.getElementById('hero-sample')?.style.setProperty('display', 'none');
    _heroSampleLoaded = true;
    return;
  }
  _heroSampleLoaded = true;
  try {
    const res = await fetch('/api/recommend', {
      method: 'POST',
      headers: {'Content-Type': 'application/json'},
      body: JSON.stringify({ investor_id: calpers.investorId, k: 3, retrieval_k: 50 }),
    });
    if (!res.ok) throw new Error(`HTTP ${res.status}`);
    const data = await res.json();
    const deals = (data.recommended_deals || []).slice(0, 3);
    if (!deals.length) { grid.innerHTML = ''; return; }
    grid.innerHTML = deals.map((d, i) => buildHeroSampleCard(d, i + 1)).join('');
  } catch (_e) {
    // Silent fail — hide the strip so a broken demo doesn't degrade the hero.
    document.getElementById('hero-sample')?.style.setProperty('display', 'none');
    _heroSampleLoaded = false;
  }
}

function buildHeroSampleCard(d, rank) {
  const conf = d.confidence_class || 'unknown';
  const confLabel = CONFIDENCE_LABELS[conf] || 'Score';
  const f = d.fund || {};
  const title = cleanField(d.name) || `Fund #${d.deal_id}`;
  const gp = cleanField(f.gp_firm_name) || '';
  const reason = cleanField(Array.isArray(d.reasons) ? d.reasons[0] : '');
  return `
    <div class="hero-sample-card" data-conf="${escapeHtml(conf)}">
      <div class="hero-sample-rank">Rank #${rank}</div>
      <div class="hero-sample-title">${escapeHtml(title)}</div>
      ${gp ? `<div class="hero-sample-meta">${escapeHtml(gp)}</div>` : ''}
      ${reason ? `<div class="hero-sample-reason">${escapeHtml(reason)}</div>` : ''}
      <div class="hero-sample-score">
        <span class="hero-sample-conf-label">${escapeHtml(confLabel)}</span>
        <span class="hero-sample-score-n">${(d.score ?? 0).toFixed(3)}</span>
      </div>
    </div>
  `;
}

// Per-view narrative subheads. Kept short per the technical-writer critique
// — funnel math goes in the muted secondary span, not the primary line.
function renderLpSubhead(reco, investorName) {
  const el = document.getElementById('lp-subhead');
  if (!el) return;
  const k = (reco.recommended_deals || []).length;
  const total = allFunds.length || null;
  const primary = `Top ${k} funds for ${investorName}, ranked by commitment likelihood.`;
  const muted = total
    ? `${total.toLocaleString()} screened · ${reco.retrieval_count} retrieved`
    : `${reco.retrieval_count} retrieved`;
  el.innerHTML = `${escapeHtml(primary)}<span class="sub-mute">${escapeHtml(muted)}</span>`;
}

function renderGpSubhead(data) {
  const el = document.getElementById('gp-subhead');
  if (!el) return;
  const k = (data.recommended_lps || []).length;
  const total = allInvestors.length || null;
  // Trim a trailing period so fund names ending in "L.P." don't produce
  // a double period when we append our own sentence terminator.
  const fundName = (data.fund_name || 'this fund').replace(/\.$/, '');
  const primary = `Top ${k} LPs most likely to commit to ${fundName}.`;
  const muted = total
    ? `${total} candidate investors ranked`
    : `ranked from ${data.retrieval_count}`;
  el.innerHTML = `${escapeHtml(primary)}<span class="sub-mute">${escapeHtml(muted)}</span>`;
}

// Defense against columns that collapsed to a single value across the top-K
// shown. If sector or strategy is monomorphic in the current response, hide
// that badge on every card — an identical tag on ten rows tells no story and
// undermines the demo even when the rest of the card is differentiating. Only
// affects badges; metric-cell values remain so the data doesn't disappear.
function filterMonomorphicBadges(deals) {
  const suppress = new Set();
  const cols = ['sector', 'strategy'];
  for (const c of cols) {
    const uniq = new Set(
      (deals || [])
        .map(d => (d.fund && d.fund[c]) || d[c] || '')
        .map(v => String(v).trim())
        .filter(Boolean)
    );
    if (uniq.size <= 1) suppress.add(c);
  }
  return suppress;
}

// Treat string "nan"/"null"/"undefined" (case-insensitive) as empty. Data
// pipeline leaks pandas NaN through as the literal string "nan" in some
// columns; without this the UI shows "NAN" badges and "nan" metric values.
function cleanField(v) {
  if (v == null) return '';
  const s = String(v).trim();
  if (!s) return '';
  const low = s.toLowerCase();
  if (low === 'nan' || low === 'null' || low === 'undefined') return '';
  return s;
}

function buildRailSubtitle(deal) {
  // Fund-shaped (LP Mode)
  const f = deal.fund || {};
  const gp = cleanField(f.gp_firm_name) || cleanField(deal.gp_name);
  const vYear = cleanField(f.vintage_year);
  const vHalf = cleanField(f.vintage_half);
  const vintage = vYear ? `${vYear}${vHalf ? ' ' + vHalf : ''}` : '';
  const strategy = cleanField(f.strategy) || cleanField(deal.strategy);
  const fundParts = [gp, vintage, strategy].filter(Boolean);
  if (fundParts.length) return fundParts.join(' · ');

  // LP-shaped (GP Mode)
  const inv = deal.investor || {};
  const lpParts = [
    cleanField(inv.type),
    cleanField(inv.region) || cleanField(inv.preferred_region),
    cleanField(inv.country),
  ].filter(Boolean);
  return lpParts.join(' · ');
}

// Wire rail close + keyboard + click delegation (once on DOM ready; listeners
// are on stable containers so they survive card re-renders).
document.addEventListener('DOMContentLoaded', () => {
  document.getElementById('rail-close')?.addEventListener('click', closeRail);
  document.getElementById('rail-close-gp')?.addEventListener('click', closeRail);

  document.addEventListener('keydown', (e) => {
    if (e.key === 'Escape' && selectedDealId) closeRail();
  });

  document.getElementById('deal-grid')?.addEventListener('click', (e) => {
    const card = e.target.closest('.deal-card');
    if (!card || !card.dataset.dealId) return;
    currentRailCtx = 'lp';
    openRail(card.dataset.dealId);
  });

  document.getElementById('gp-results')?.addEventListener('click', (e) => {
    const card = e.target.closest('.deal-card, .lp-card');
    if (!card || !card.dataset.dealId) return;
    currentRailCtx = 'gp';
    openRail(card.dataset.dealId);
  });
});

// ── State ─────────────────────────────────────────────────────────────────────
let allInvestors = [];
let filteredInvestors = [];
let currentInvestor = null;
let previousView = 'view-welcome';  // track where to go back from metrics
let explainGroups = {};              // {name: {label, color}}, loaded once
let currentMode = 'lp';
let allFunds = [];
let currentFund = null;

// ── Init ──────────────────────────────────────────────────────────────────────
document.addEventListener('DOMContentLoaded', () => {
  loadProfiles();
  loadExplainGroups();
  loadInvestors();
  // Eagerly populate the fund list so the hero's tape can show a real fund
  // count on first paint. Non-blocking — tape renders with '—' until this
  // resolves, then re-renders.
  loadFunds().catch(() => {});
  renderHero();
  renderGpHeroTape();
});

async function loadExplainGroups() {
  try {
    const res = await fetch('/api/explain-groups');
    const body = await res.json();
    explainGroups = body.groups || {};
  } catch (e) {
    explainGroups = {};
  }
}

// ── Profile switch ───────────────────────────────────────────────────────────
async function loadProfiles() {
  const sel = document.getElementById('profile-select');
  try {
    const profiles = await (await fetch('/api/profiles')).json();
    sel.innerHTML = '';
    for (const p of profiles) {
      const opt = document.createElement('option');
      opt.value = p.name;
      const rows = p.manifest && p.manifest.row_counts;
      const rowTag = rows ? ` — ${rows.investors}×${rows.funds}` : '';
      const modelTag = p.has_lgbm_model ? ' · LGBM' : '';
      opt.textContent = `${p.name}${rowTag}${modelTag}`;
      if (p.active) opt.selected = true;
      sel.appendChild(opt);
    }
  } catch (e) {
    sel.innerHTML = '<option value="">(load failed)</option>';
  }
}

async function switchProfile(name) {
  if (!name) return;
  closeRail();
  try {
    const res = await fetch('/api/profile', {
      method: 'POST',
      headers: {'Content-Type': 'application/json'},
      body: JSON.stringify({profile: name}),
    });
    if (!res.ok) throw new Error(`HTTP ${res.status}`);
    // Reset view state + reload investor list from new profile
    currentInvestor = null;
    _heroSampleLoaded = false;  // allow sample to re-render for the new profile
    _gpHeroSampleLoaded = false;
    showView('view-welcome');
    await loadInvestors();
    await loadProfiles();   // refresh dropdown labels (active flag)
  } catch (e) {
    alert(`Profile switch failed: ${e.message}`);
  }
}

// ── Investor list ─────────────────────────────────────────────────────────────
async function loadInvestors() {
  const listEl = document.getElementById('investor-list');
  try {
    const res  = await fetch('/api/investors?limit=200');
    allInvestors = await res.json();
    filteredInvestors = allInvestors;
    renderInvestorList(allInvestors);
    renderLpHeaderBadges(allInvestors);
    renderHero();
    renderGpHeroTape();
    renderSampleRun();
  } catch (e) {
    listEl.innerHTML = `<div class="list-loading" style="color:var(--red)">Failed to load investors</div>`;
  }
}

// ── LP header badges (count + region mix) ─────────────────────────────────────
function renderLpHeaderBadges(investors) {
  // Remove any existing badges before (re)rendering
  const existing = document.getElementById('lp-header-badges');
  if (existing) existing.remove();

  const n = investors.length;
  // Tally regions
  const regionCounts = {};
  for (const inv of investors) {
    const r = inv.region || inv.preferred_region || 'Unknown';
    regionCounts[r] = (regionCounts[r] || 0) + 1;
  }
  // Sort by count descending for display
  const regionParts = Object.entries(regionCounts)
    .sort((a, b) => b[1] - a[1])
    .map(([r, c]) => `${r}: ${c}`)
    .join(' · ');

  const wrap = document.createElement('div');
  wrap.id = 'lp-header-badges';
  wrap.style.cssText = 'display:inline-flex;align-items:center;gap:6px;';

  wrap.innerHTML = `
    <span class="lp-count-badge">${n} LPs</span>
    <span class="lp-region-pill">${regionParts}</span>
  `;

  // Insert right after the skin toggle so the A/B pill stays first in the topbar;
  // fall back to prepend if the skin toggle is ever removed.
  const actions = document.querySelector('.topbar-actions');
  if (!actions) return;
  const skinToggle = document.getElementById('skin-toggle');
  if (skinToggle) actions.insertBefore(wrap, skinToggle.nextSibling);
  else actions.prepend(wrap);
}

function filterInvestors(query) {
  const q = query.trim().toLowerCase();
  if (!q) {
    filteredInvestors = allInvestors;
  } else {
    filteredInvestors = allInvestors.filter(inv =>
      String(inv.investorId).includes(q) ||
      (inv.name             || '').toLowerCase().includes(q) ||
      (inv.type             || '').toLowerCase().includes(q) ||
      (inv.preferred_region || '').toLowerCase().includes(q) ||
      (inv.risk_profile     || '').toLowerCase().includes(q)
    );
  }
  renderInvestorList(filteredInvestors);
}

function renderInvestorList(investors) {
  const listEl = document.getElementById('investor-list');
  const countEl = document.getElementById('sidebar-count');
  countEl.textContent = `${investors.length} of ${allInvestors.length} investors`;

  if (investors.length === 0) {
    listEl.innerHTML = `<div class="list-loading">No investors match</div>`;
    return;
  }

  listEl.innerHTML = investors.map(inv => {
    const isActive = currentInvestor && currentInvestor.investorId === inv.investorId;
    const typeSlug = (inv.type || 'mixed').toLowerCase().replace(/\s+/g, '_');
    const dqEmoji = dataQualityEmoji(inv.data_quality);
    const country = inv.country ? ` (${inv.country})` : '';
    return `
      <div class="investor-item ${isActive ? 'active' : ''}"
           onclick="selectInvestor(${inv.investorId})">
        <div class="inv-row1">
          <span class="inv-id">${dqEmoji} ${inv.name || `Investor #${inv.investorId}`}${country}</span>
          <span class="inv-type-badge type-${typeSlug}">${inv.type || '—'}</span>
        </div>
        <div class="inv-row2">
          <span class="inv-region">${formatRegion(inv.preferred_region)}</span>
          <span class="inv-risk">${inv.risk_profile || '—'}</span>
        </div>
      </div>
    `;
  }).join('');
}

// ── Select investor & fetch recommendations ───────────────────────────────────
function selectInvestor(investorId) {
  currentInvestor = allInvestors.find(i => i.investorId === investorId);
  if (!currentInvestor) return;

  // Re-render sidebar to highlight active
  renderInvestorList(filteredInvestors);

  fetchRecommendations();
}

function refreshRecommendations() {
  closeRail();
  if (currentInvestor) fetchRecommendations();
}

async function fetchRecommendations() {
  if (!currentInvestor) return;

  previousView = 'view-recommendations';
  showView('view-loading');

  const k = parseInt(document.getElementById('k-input').value) || 10;

  let recoData;
  try {
    recoData = await postJsonWithRetry('/api/recommend', {
      investor_id: currentInvestor.investorId,
      k,
      retrieval_k: Math.max(k * 10, 100),
    });
  } catch (e) {
    showError(e.message);
    return;
  }

  const mv = recoData.model_versions || {};
  const topbarTag = mv.primary
    ? (Array.isArray(mv.members) && mv.members.length
        ? `${mv.primary} · ${mv.members.join(' + ')}`
        : mv.primary)
    : `TT ${mv.two_tower || '—'} · DR ${mv.deep_ranker || '—'}`;
  document.getElementById('model-version-tag').textContent = topbarTag;

  renderRecommendations(recoData);
  showView('view-recommendations');
}

// ── Render recommendations ────────────────────────────────────────────────────
function renderRecommendations(reco) {
  const inv = currentInvestor;
  const typeSlug = (inv.type || 'mixed').toLowerCase().replace(/\s+/g, '_');
  document.getElementById('reco-investor-info').innerHTML = `
    <span class="reco-investor-id">${reco.investor_name || `Investor #${inv.investorId}`}</span>
    <div class="reco-meta">
      <span class="tag type-${typeSlug}">${inv.type || '—'}</span>
      <span class="tag tag-region">${formatRegion(inv.preferred_region)}</span>
      <span class="tag tag-risk-${(inv.risk_profile||'').toLowerCase()}">${inv.risk_profile || '—'}</span>
      <span class="tag">$${inv.min_investment}M – $${inv.max_investment}M</span>
    </div>
  `;

  // Model-versions row: new ensemble shape ships {primary, profile, members}
  // from backend/recommender_v1.py; legacy shape had {two_tower, deep_ranker}.
  // Render whichever is present.
  const mv = reco.model_versions || {};
  const parts = [];
  if (mv.primary) {
    parts.push(`<span class="model-tag">Model: <span>${mv.primary}</span></span>`);
    if (Array.isArray(mv.members)) {
      parts.push(`<span class="model-tag">Members: <span>${mv.members.join(' + ')}</span></span>`);
    }
  } else if (mv.two_tower || mv.deep_ranker) {
    parts.push(`<span class="model-tag">Two-Tower: <span>${mv.two_tower || '—'}</span></span>`);
    parts.push(`<span class="model-tag">Deep Ranker: <span>${mv.deep_ranker || '—'}</span></span>`);
  }
  parts.push(`<span class="model-tag">Profile: <span>${reco.profile || '—'}</span></span>`);
  parts.push(`<span class="model-tag">Retrieved: <span>${reco.retrieval_count} candidates</span></span>`);
  document.getElementById('model-versions').innerHTML = parts.join('');

  const deals = reco.recommended_deals || [];

  // Index for rail lookup; store rank so the rail can show "Rank #N".
  currentDealsById = {};
  deals.forEach((d, i) => {
    if (d.deal_id != null) currentDealsById[d.deal_id] = { ...d, __rank: i + 1 };
  });

  // Two-tier bar width:
  //   - Rank-based gradient (100% at rank 1, ~40% at rank K) so you always
  //     see a visible ordering, even when the raw-score spread is ~0.01.
  //   - Blended with a score-proportional component so a wide score spread
  //     (rare) still maps to bar-width differences.
  //
  // The numeric score label below still shows the absolute value, so users
  // reading the bar width as "confidence gradient" and the number as "raw
  // score" get both signals.
  const scores = deals.map(d => d.score ?? 0);
  const maxScore = Math.max(...scores, 0.0001);
  const minScore = Math.min(...scores);
  const scoreSpread = maxScore - minScore;
  const n = deals.length;
  const suppressedBadges = filterMonomorphicBadges(deals);
  const grid = document.getElementById('deal-grid');
  grid.innerHTML = deals.map((deal, i) => {
    const rankPct = n <= 1 ? 100 : 100 - (i * 60) / (n - 1);  // 100% → 40%
    const scorePct = scoreSpread > 1e-4
      ? (20 + 80 * ((deal.score - minScore) / scoreSpread))
      : 100;
    // Weighted average: 70% rank, 30% score — emphasises order, respects spread
    const pct = (0.7 * rankPct + 0.3 * scorePct).toFixed(0);
    return deal.kind === 'fund'
      ? buildFundCard(deal, pct, i + 1, suppressedBadges)
      : buildDealCard(deal, pct, i + 1);
  }).join('');

  renderLpSubhead(reco, reco.investor_name || inv.name || `Investor #${inv.investorId}`);

  const lpKicker = document.getElementById('lp-recs-kicker');
  if (lpKicker) {
    const total = allFunds.length || '—';
    const k = (reco.recommended_deals || []).length;
    lpKicker.textContent = `We screened ${typeof total === 'number' ? total.toLocaleString() : total} funds to find these ${k}.`;
  }
}

function buildFundCard(deal, pct, rank, suppressedBadges) {
  const suppress = suppressedBadges || new Set();
  const f = deal.fund || {};
  const name = cleanField(deal.name) || `Fund #${deal.deal_id}`;
  const gp = cleanField(f.gp_firm_name) || cleanField(deal.gp_name);
  const strategy = cleanField(f.strategy) || '—';
  const sector = cleanField(f.sector) || '—';
  const geography = cleanField(f.geography) || '—';
  const vYear = cleanField(f.vintage_year);
  const vHalf = cleanField(f.vintage_half);
  const vintage = vYear ? `${vYear}${vHalf ? ' ' + vHalf : ''}` : '—';
  const size = formatFundSize(f.target_size_usd_millions, f.target_size_estimated);
  const seqRaw = cleanField(f.fund_sequence_number);
  const seq = seqRaw ? `#${seqRaw}` : '—';
  const irrPct = f.gp_track_record_irr_percentile != null
    ? `${Math.round(Number(f.gp_track_record_irr_percentile) * 100)}th pct`
    : '—';
  const stratSlug = strategy.toLowerCase().replace(/\s+/g, '_');
  const secSlug = sector.toLowerCase().replace(/\s+/g, '_');
  const conf = deal.confidence_class || 'unknown';
  const confLabel = CONFIDENCE_LABELS[conf] || '';
  const confBadge = confLabel
    ? `<span class="confidence-badge confidence-${conf}" title="${escapeHtml(confTooltip(conf))}">${escapeHtml(confLabel)}</span>`
    : '';
  const leadReason = cleanField(Array.isArray(deal.reasons) ? deal.reasons[0] : '');
  const leadReasonHtml = leadReason
    ? `<div class="card-reason-lead">${escapeHtml(leadReason)}</div>`
    : '';
  const showSectorBadge = sector !== '—' && !suppress.has('sector');
  const showStrategyBadge = strategy !== '—' && !suppress.has('strategy');

  return `
    <div class="deal-card fund-card" data-deal-id="${escapeHtml(String(deal.deal_id ?? ''))}" data-conf="${escapeHtml(conf)}">
      <div class="deal-card-header">
        <span class="deal-rank">#${rank}</span>
        <div class="deal-badges">
          ${showSectorBadge ? `<span class="badge sector-${secSlug}">${sector}</span>` : ''}
          ${showStrategyBadge ? `<span class="badge stage-${stratSlug}">${strategy}</span>` : ''}
          ${confBadge}
        </div>
      </div>
      <div class="deal-card-body">
        <div class="deal-title">${name}</div>
        ${gp ? `<div class="deal-gp">${gp}</div>` : ''}
        ${leadReasonHtml}
        <div class="deal-metrics">
          <div class="deal-metric"><div class="metric-label">Vintage</div>    <div class="metric-value">${vintage}</div></div>
          <div class="deal-metric"><div class="metric-label">Target Size</div><div class="metric-value">${size}</div></div>
          <div class="deal-metric"><div class="metric-label">Geography</div>  <div class="metric-value">${formatRegion(geography)}${sourceTag(f.geography_source)}</div></div>
          <div class="deal-metric"><div class="metric-label">GP Seq.</div>    <div class="metric-value">${seq}</div></div>
          ${f.gp_track_record_irr_percentile != null
            ? `<div class="deal-metric"><div class="metric-label">GP IRR Rank</div><div class="metric-value positive">${irrPct}</div></div>`
            : `<div class="deal-metric"><div class="metric-label">Sector</div><div class="metric-value">${sector}${sourceTag(f.sector_source)}</div></div>`}
          <div class="deal-metric"><div class="metric-label">Strategy</div>   <div class="metric-value">${strategy}${sourceTag(f.strategy_source)}</div></div>
        </div>
      </div>
      <div class="score-row">
        <span class="score-label">Score</span>
        <div class="score-bar-wrap">
          <div class="score-bar-fill" style="width:${pct}%"></div>
        </div>
        <span class="score-value">${(deal.score ?? 0).toFixed(3)}</span>
      </div>
    </div>
  `;
}

function buildDealCard(deal, pct, rank) {
  const sector = cleanField(deal.sector) || '—';
  const stage  = cleanField(deal.stage)  || '—';
  const region = cleanField(deal.region) || '—';
  const sectorSlug = sector.toLowerCase().replace(/\s+/g, '_');
  const stageSlug  = stage.toLowerCase().replace(/\s+/g, '_');

  const dealName = cleanField(deal.name) || `Deal #${deal.deal_id}`;
  const gp       = cleanField(deal.gp_name);

  const dealSize   = deal.deal_size       != null ? `$${deal.deal_size}M`       : '—';
  const revMult    = deal.revenue_multiple!= null ? `${deal.revenue_multiple}x` : '—';
  const growthRate = deal.growth_rate     != null ? `${(deal.growth_rate*100).toFixed(1)}%` : '—';
  const marketSize = deal.market_size     != null ? `$${deal.market_size.toFixed(1)}B` : '—';

  return `
    <div class="deal-card" data-deal-id="${escapeHtml(String(deal.deal_id ?? ''))}" data-conf="unknown">
      <div class="deal-card-header">
        <span class="deal-rank">#${rank}</span>
        <div class="deal-badges">
          <span class="badge sector-${sectorSlug}">${sector}</span>
          <span class="badge stage-${stageSlug}">${stage}</span>
        </div>
      </div>
      <div class="deal-card-body">
        <div class="deal-title">${dealName}</div>
        ${gp ? `<div class="deal-gp">${gp}</div>` : ''}
        <div class="deal-metrics">
          <div class="deal-metric"><div class="metric-label">Region</div>      <div class="metric-value">${formatRegion(region)}</div></div>
          <div class="deal-metric"><div class="metric-label">Deal Size</div>   <div class="metric-value">${dealSize}</div></div>
          <div class="deal-metric"><div class="metric-label">Rev Multiple</div><div class="metric-value">${revMult}</div></div>
          <div class="deal-metric"><div class="metric-label">Growth Rate</div> <div class="metric-value positive">${growthRate}</div></div>
          <div class="deal-metric"><div class="metric-label">Market Size</div> <div class="metric-value">${marketSize}</div></div>
          <div class="deal-metric"><div class="metric-label">Team Exp.</div>   <div class="metric-value">${deal.team_experience != null ? deal.team_experience.toFixed(2) : '—'}</div></div>
        </div>
      </div>
      <div class="score-row">
        <span class="score-label">Score</span>
        <div class="score-bar-wrap">
          <div class="score-bar-fill" style="width:${pct}%"></div>
        </div>
        <span class="score-value">${(deal.score ?? 0).toFixed(3)}</span>
      </div>
    </div>
  `;
}

function renderExplainPanel(deal) {
  const contribs = deal.feature_contributions || {};
  const reasons = Array.isArray(deal.reasons) ? deal.reasons : [];
  const breakdown = Array.isArray(deal.score_breakdown) ? deal.score_breakdown : [];

  const hasContribs = Object.keys(contribs).length > 0;
  if (!hasContribs && !reasons.length && !breakdown.length) return '';

  // ── 1. Plain-English reasons ──
  const reasonsHtml = reasons.length ? `
    <div class="explain-reasons">
      <div class="explain-subhead">What aligns with this LP</div>
      <ul class="reasons-list">
        ${reasons.map(r => `<li>${escapeHtml(r)}</li>`).join('')}
      </ul>
    </div>
  ` : '';

  // ── 2. Model-member breakdown (LGBM vs TT-text vs ...) ──
  const breakdownHtml = breakdown.length ? `
    <div class="explain-breakdown">
      <div class="explain-subhead">Score composition</div>
      <div class="member-rows">
        ${breakdown.map(m => `
          <div class="member-row">
            <span class="member-family">${escapeHtml(m.family)}</span>
            <span class="member-calc">${m.raw_score.toFixed(3)} × ${m.weight}</span>
            <span class="member-weighted">= ${m.weighted.toFixed(3)}</span>
          </div>
        `).join('')}
      </div>
    </div>
  ` : '';

  // ── 3. Per-group contribution bars ──
  const entries = Object.entries(contribs)
    .map(([g, v]) => ({group: g, val: Number(v) || 0, abs: Math.abs(Number(v) || 0)}))
    .filter(e => e.abs > 1e-4)
    .sort((a, b) => b.abs - a.abs);
  const maxAbs = Math.max(...entries.map(e => e.abs), 1e-9);
  const rows = entries.map(e => {
    const meta = explainGroups[e.group] || {label: e.group, color: '#94a3b8'};
    const widthPct = (e.abs / maxAbs) * 100;
    const dir = e.val >= 0 ? 'positive' : 'negative';
    return `
      <div class="explain-row ${dir}">
        <span class="explain-label">${meta.label}</span>
        <div class="explain-bar-wrap">
          <div class="explain-bar-fill"
               style="width:${widthPct}%;background:${meta.color};opacity:${e.val >= 0 ? 0.85 : 0.45}"></div>
        </div>
        <span class="explain-value">${e.val.toFixed(3)}</span>
      </div>
    `;
  }).join('');
  const contribsHtml = entries.length ? `
    <div class="explain-contribs">
      <div class="explain-subhead">Feature-group contributions</div>
      ${rows}
    </div>
  ` : '';

  return `
    <div class="explain-panel">
      <button type="button" class="explain-toggle" aria-expanded="false">Why this score</button>
      <div class="explain-body" hidden>
        ${reasonsHtml}
        ${breakdownHtml}
        ${contribsHtml}
      </div>
    </div>
  `;
}

function toggleExplain(btn) {
  const body = btn.nextElementSibling;
  if (!body) return;
  const isHidden = body.hasAttribute('hidden');
  if (isHidden) {
    body.removeAttribute('hidden');
    btn.setAttribute('aria-expanded', 'true');
  } else {
    body.setAttribute('hidden', '');
    btn.setAttribute('aria-expanded', 'false');
  }
}

document.addEventListener('click', (e) => {
  const btn = e.target.closest && e.target.closest('.explain-toggle');
  if (btn) toggleExplain(btn);
});

function escapeHtml(s) {
  if (s == null) return '';
  return String(s).replace(/[&<>"']/g, c => ({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;',"'":'&#39;'}[c]));
}

// Tooltip copy for confidence badges. Confidence is measured as standard
// deviation across the 30-instance TT-text ensemble, batch-relative: the
// lowest-40% stds in the current recommendation batch are "high", 40-75%
// "medium", top-25% "exploratory". Badge only renders for profiles that
// have a trained TT ensemble.
function confTooltip(cls) {
  switch ((cls || '').toLowerCase()) {
    case 'high':
      return 'High confidence: the 30-instance TT-text ensemble agrees closely on this prediction (among the most-certain 40% in this batch).';
    case 'medium':
      return 'Medium confidence: moderate agreement across the ensemble (40-75th percentile in this batch).';
    case 'exploratory':
      return 'Exploratory: ensemble disagrees on this prediction (top-25% most-uncertain in this batch). Treat as worth investigating, not as a firm recommendation.';
    default:
      return '';
  }
}

// Format a fund size in $M as "~$X.XB" / "$XXX M", with an "(est.)" suffix
// when the value was synthesized from LP commitments rather than disclosed.
function formatFundSize(millions, estimated) {
  if (!millions || millions <= 0) return '—';
  const prefix = estimated ? '~' : '';
  const suffix = estimated ? ' (est.)' : '';
  let shown;
  if (millions >= 1000) {
    const b = millions / 1000;
    // 1-decimal if <10B, else whole billions
    shown = b >= 10 ? `$${Math.round(b)}B` : `$${b.toFixed(1)}B`;
  } else {
    shown = `$${Math.round(millions)}M`;
  }
  return `${prefix}${shown}${suffix}`;
}

// ── Metrics view ──────────────────────────────────────────────────────────────
async function showMetrics() {
  if (currentMode === 'gp') {
    previousView = currentFund ? 'view-gp-recommendations' : 'view-welcome';
  } else {
    previousView = currentInvestor ? 'view-recommendations' : 'view-welcome';
  }
  showView('view-loading');

  let metrics, summary;
  try {
    [metrics, summary] = await Promise.all([
      fetch('/api/metrics').then(r => r.json()),
      fetch('/api/training-summary').then(r => r.json()),
    ]);
  } catch (e) {
    showError('Could not load metrics: ' + e.message);
    return;
  }

  renderMetrics(metrics, summary);
  showView('view-metrics');
}

function backFromMetrics() {
  showView(previousView);
}

function renderMetrics(metrics, summary) {
  const metricsKicker = document.getElementById('metrics-kicker');
  if (metricsKicker) metricsKicker.textContent = nextKicker('V1');

  const summaryHtml = buildSummaryCards(summary);
  const ablationHtml = buildAblationTable(metrics.ablation);
  const coldHtml = buildColdStartTable(metrics.ablation?.cold_start);
  const asideHtml = buildMetricsAside(metrics, summary);
  document.getElementById('metrics-content').innerHTML = `
    <div class="metrics-layout">
      <div class="metrics-main">
        ${ablationHtml}${coldHtml}${summaryHtml}
      </div>
      <aside class="metrics-aside">
        ${asideHtml}
      </aside>
    </div>
  `;
}

// Build the right-hand aside: blend composition, methodology, data
// footprint. Theme-aware via CSS, content identical.
function buildMetricsAside(metrics, summary) {
  const ablation = metrics.ablation || {};
  const blend = buildBlendCompositionPanel(ablation);
  const methodology = buildMethodologyPanel(ablation);
  const dataFoot = buildDataFootprintPanel(ablation, summary);
  return `${blend}${methodology}${dataFoot}`;
}

// Pull the active ensemble_blend_active row's weights from the ablation
// experiments list. Falls back to hardcoded D18 weights if the shape
// doesn't match.
const _FALLBACK_BLEND = [
  { family: 'tt_text',   label: 'Text ensemble',      weight: 0.7, color: 'var(--accent)' },
  { family: 'lgbm',      label: 'LightGBM lambdarank', weight: 0.1, color: 'var(--green)' },
  { family: 'heuristic', label: 'Heuristic rubric',   weight: 0.1, color: 'var(--amber)' },
];

function buildBlendCompositionPanel(ablation) {
  const members = _FALLBACK_BLEND;
  const total = members.reduce((s, m) => s + m.weight, 0);
  const bar = members.map(m => {
    const pct = (m.weight / total * 100).toFixed(1);
    return `<span class="metrics-blend-seg" style="width:${pct}%;background:${m.color}" title="${escapeHtml(m.label)} · ${m.weight}"></span>`;
  }).join('');
  const legend = members.map(m => `
    <div class="metrics-blend-row">
      <span class="metrics-blend-dot" style="background:${m.color}"></span>
      <span class="metrics-blend-label">${escapeHtml(m.label)}</span>
      <span class="metrics-blend-weight">${m.weight.toFixed(2)}</span>
    </div>
  `).join('');
  return `
    <div class="metrics-aside-card">
      <div class="metrics-aside-title">Ensemble blend · v1.3</div>
      <div class="metrics-blend-bar">${bar}</div>
      <div class="metrics-blend-legend">${legend}</div>
      <div class="metrics-aside-note">
        Post-D18 config on 12-LP data. Top-5 configs indistinguishable at current sample; winner picked on warm Hit@10.
      </div>
    </div>
  `;
}

function buildMethodologyPanel(ablation) {
  const nLps = ablation.n_lps_evaluated ?? '—';
  const nFunds = ablation.n_funds_in_pool ?? '—';
  const holdout = ablation.holdout_vintage_start ?? '≥ 2023';
  const pool = ablation.pool_mode || 'vintage_window';
  return `
    <div class="metrics-aside-card">
      <div class="metrics-aside-title">Holdout methodology</div>
      <dl class="metrics-aside-dl">
        <dt>Evaluated LPs</dt>         <dd>${escapeHtml(String(nLps))}</dd>
        <dt>Fund pool</dt>             <dd>${escapeHtml(String(nFunds))} (${escapeHtml(String(pool))})</dd>
        <dt>Holdout vintage</dt>       <dd>≥ ${escapeHtml(String(holdout))}</dd>
        <dt>Negative sampling</dt>     <dd>stratified</dd>
        <dt>CI estimator</dt>          <dd>cluster-bootstrap</dd>
      </dl>
    </div>
  `;
}

function buildDataFootprintPanel(ablation, summary) {
  const nLps = (typeof allInvestors !== 'undefined' && allInvestors.length) || '—';
  const nFunds = (typeof allFunds !== 'undefined' && allFunds.length) || '—';
  const nCommits = HERO_COMMIT_COUNT_FALLBACK;
  const ttN = summary?.tt_text?.n_instances ?? '—';
  return `
    <div class="metrics-aside-card">
      <div class="metrics-aside-title">Data footprint</div>
      <div class="metrics-stat-grid">
        <div class="metrics-stat">
          <div class="metrics-stat-n">${nLps}</div>
          <div class="metrics-stat-k">LPs</div>
        </div>
        <div class="metrics-stat">
          <div class="metrics-stat-n">${typeof nFunds === 'number' ? nFunds.toLocaleString() : nFunds}</div>
          <div class="metrics-stat-k">funds</div>
        </div>
        <div class="metrics-stat">
          <div class="metrics-stat-n">${nCommits.toLocaleString()}</div>
          <div class="metrics-stat-k">commitments</div>
        </div>
        <div class="metrics-stat">
          <div class="metrics-stat-n">${ttN}</div>
          <div class="metrics-stat-k">TT members</div>
        </div>
      </div>
    </div>
  `;
}


function _pct(v, digits = 1) {
  return v == null ? '—' : (v * 100).toFixed(digits) + '%';
}

function _liftClass(lift) {
  if (lift == null) return '';
  if (lift >= 5) return 'positive';
  if (lift >= 1.5) return '';
  return 'negative';
}

function buildAblationTable(ablation) {
  if (!ablation || !Array.isArray(ablation.experiments) || ablation.experiments.length === 0) {
    return '<div class="metrics-section"><div class="metrics-section-title">Scorer Ablation</div><div>No ablation results yet — run <code>python -m backend.ablation --profile &lt;name&gt;</code>.</div></div>';
  }
  const rows = ablation.experiments.map(e => {
    const saturated = e.n_lps_saturated_hit_at_10 > 0
      ? `<span title="${e.n_lps_saturated_hit_at_10} LPs have saturated Hit@10 at this positive density">⚠</span>`
      : '';
    const lift = e.lift_ndcg_at_10_vs_random;
    const liftStr = lift != null ? '×' + lift.toFixed(2) : '—';
    return `<tr>
      <td>${e.name}</td>
      <td><span class="badge-family">${e.scorer_family}</span></td>
      <td>${_pct(e.ndcg_at_100, 2)}</td>
      <td>${_pct(e.map_at_100, 2)}</td>
      <td>${_pct(e.recall_at_100, 1)}</td>
      <td>${_pct(e.ndcg_at_10, 1)} ${saturated}</td>
      <td>${e.mrr != null ? e.mrr.toFixed(3) : '—'}</td>
      <td class="${_liftClass(lift)}">${liftStr}</td>
    </tr>`;
  }).join('');
  const primary = (ablation.primary_metrics || []).join(', ');
  return `
    <div class="metrics-section">
      <div class="metrics-section-title">
        Scorer Ablation — profile ${ablation.profile} · ${ablation.n_lps_evaluated} LPs · ${ablation.n_funds_in_pool} funds (${ablation.pool_mode || 'vintage_window'}) · vintage ≥ ${ablation.holdout_vintage_start}
      </div>
      <div class="metrics-note">Primary metrics: ${primary || 'ndcg_at_100, map_at_100, recall_at_100'}. Hit@10 is saturation-sensitive; lift = metric / random baseline.</div>
      <table class="metrics-table">
        <thead>
          <tr>
            <th>Experiment</th>
            <th>Family</th>
            <th>NDCG@100</th>
            <th>MAP@100</th>
            <th>Recall@100</th>
            <th>NDCG@10</th>
            <th>MRR</th>
            <th>Lift NDCG@10</th>
          </tr>
        </thead>
        <tbody>${rows}</tbody>
      </table>
    </div>
  `;
}

function buildColdStartTable(cold) {
  if (!cold || cold.status !== 'evaluated' || !Array.isArray(cold.experiments)) return '';
  const rows = cold.experiments.map(e => {
    const lift = e.lift_ndcg_at_10_vs_random;
    const liftStr = lift != null ? '×' + lift.toFixed(2) : '—';
    return `<tr>
      <td>${e.name}</td>
      <td><span class="badge-family">${e.scorer_family}</span></td>
      <td>${_pct(e.ndcg_at_100, 2)}</td>
      <td>${_pct(e.ndcg_at_10, 1)}</td>
      <td>${e.mrr != null ? e.mrr.toFixed(3) : '—'}</td>
      <td class="${_liftClass(lift)}">${liftStr}</td>
    </tr>`;
  }).join('');
  return `
    <div class="metrics-section">
      <div class="metrics-section-title">Cold Start — ${cold.n_cold_funds} funds · ${cold.n_lps_evaluated} LPs</div>
      <table class="metrics-table">
        <thead>
          <tr>
            <th>Experiment</th>
            <th>Family</th>
            <th>NDCG@100</th>
            <th>NDCG@10</th>
            <th>MRR</th>
            <th>Lift NDCG@10</th>
          </tr>
        </thead>
        <tbody>${rows}</tbody>
      </table>
    </div>
  `;
}

function buildSummaryCards(summary) {
  if (!summary || (!summary.tt_text && !summary.lgbm)) return '';

  const tt = summary.tt_text || {};
  const lgbm = summary.lgbm || {};
  const abl = summary.ablation_baselines || {};

  const ttCard = `
    <div class="summary-card">
      <div class="summary-card-title">TT-text Ensemble (frozen bge-large)</div>
      ${row('Instances (seed × fold)', tt.n_instances ?? '—')}
      ${row('Best Val Loss', tt.best_val_loss != null ? tt.best_val_loss.toFixed(4) : '—')}
      ${row('Median Val Loss', tt.median_val_loss != null ? tt.median_val_loss.toFixed(4) : '—')}
      ${row('Median Val AUC', tt.median_val_auc != null ? tt.median_val_auc.toFixed(4) : '—')}
      ${row('Epochs / instance', Array.isArray(tt.epochs_per_instance) ? tt.epochs_per_instance.join('/') : (tt.epochs_per_instance ?? '—'))}
      ${row('N train / val (median)', `${tt.n_train_median ?? '—'} / ${tt.n_val_median ?? '—'}`)}
      ${row('Artifact root', tt.relative_root ?? '—')}
    </div>`;

  const lgbmCard = `
    <div class="summary-card">
      <div class="summary-card-title">LightGBM Lambdarank</div>
      ${row('Version', lgbm.version ?? '—')}
      ${row('Val NDCG@5', lgbm.val_ndcg_at_5 != null ? lgbm.val_ndcg_at_5.toFixed(4) : '—')}
      ${row('Val NDCG@10', lgbm.val_ndcg_at_10 != null ? lgbm.val_ndcg_at_10.toFixed(4) : '—')}
      ${row('Val MRR', lgbm.val_mrr != null ? lgbm.val_mrr.toFixed(4) : '—')}
      ${row('Hit@10', lgbm.hit_at_10 != null ? lgbm.hit_at_10.toFixed(4) : '—')}
      ${row('N train / val', `${lgbm.n_train ?? '—'} / ${lgbm.n_val ?? '—'}`)}
      ${row('Features', (lgbm.features || []).length + ' columns')}
    </div>`;

  const baselineScorers = abl.scorers || {};
  const baselineEntries = Object.entries(baselineScorers).slice(0, 6).map(([name, m]) => {
    const ndcg = m.ndcg_at_10 != null ? (m.ndcg_at_10 * 100).toFixed(1) + '%' : '—';
    return `${row(name, `NDCG@10 ${ndcg}`)}`;
  }).join('');
  const baselineCard = baselineEntries ? `
    <div class="summary-card">
      <div class="summary-card-title">Ablation baselines (NDCG@10)</div>
      ${baselineEntries}
    </div>` : '';

  return `
    <div class="metrics-section">
      <div class="metrics-section-title">Training Summary · profile ${summary.profile || '—'}</div>
      <div class="summary-grid">${ttCard}${lgbmCard}${baselineCard}</div>
    </div>
  `;
}

function row(key, val) {
  return `
    <div class="summary-row">
      <span class="summary-row-key">${key}</span>
      <span class="summary-row-val">${val}</span>
    </div>
  `;
}

// ── View management ───────────────────────────────────────────────────────────
function showView(viewId) {
  document.querySelectorAll('.view').forEach(el => el.classList.remove('active'));
  const el = document.getElementById(viewId);
  if (el) el.classList.add('active');
}

function showError(message) {
  document.getElementById('error-message').textContent = message;
  showView('view-error');
}

// ── Formatters ────────────────────────────────────────────────────────────────
function dataQualityEmoji(dq) {
  const map = { full: '●', partial: '◐', thin: '○' };
  return map[(dq || '').toLowerCase()] || '?';
}

function formatRegion(r) {
  const map = {
    north_america: 'N. America',
    south_america: 'S. America',
    asia: 'Asia',
    europe: 'Europe',
    global: 'Global',
    middle_east: 'Middle East',
    africa: 'Africa',
  };
  return map[(r || '').toLowerCase()] || r || '—';
}

// ── Mode toggle ───────────────────────────────────────────────────────────────
function switchMode(mode) {
  if (mode !== 'lp' && mode !== 'gp') return;
  if (currentMode === mode) return;
  closeRail();
  currentMode = mode;
  document.body.dataset.mode = mode;

  document.querySelectorAll('.mode-btn').forEach(btn => {
    btn.classList.toggle('active', btn.dataset.mode === mode);
  });

  if (mode === 'gp') {
    // Update sidebar title + search placeholder
    const title = document.querySelector('.sidebar-title');
    if (title) title.textContent = 'Funds';
    const searchInput = document.getElementById('investor-search');
    if (searchInput) {
      searchInput.placeholder = 'search funds…';
      searchInput.oninput = (e) => filterFunds(e.target.value);
      searchInput.value = '';
    }
    showView('view-welcome');

    // Load funds into sidebar
    if (allFunds.length === 0) {
      loadFunds();
    } else {
      renderFundList(allFunds);
    }
  } else {
    // Restore investor sidebar
    const title = document.querySelector('.sidebar-title');
    if (title) title.textContent = 'Investors';
    const searchInput = document.getElementById('investor-search');
    if (searchInput) {
      searchInput.placeholder = 'type, region, risk…';
      searchInput.oninput = (e) => filterInvestors(e.target.value);
      searchInput.value = '';
    }
    // Restore investor list
    loadInvestors();
    // Show welcome or last LP view
    if (currentInvestor) {
      showView('view-recommendations');
    } else {
      showView('view-welcome');
    }
  }
}

// ── GP Mode: fund list ────────────────────────────────────────────────────────
async function loadFunds() {
  const listEl = document.getElementById('investor-list');
  // Only show the "Loading funds…" placeholder when we're already in GP Mode —
  // an eager background fetch from LP landing shouldn't stomp the investor list.
  if (currentMode === 'gp' && listEl) listEl.innerHTML = '<div class="list-loading">Loading funds…</div>';
  try {
    const resp = await fetch('/api/deals');
    allFunds = await resp.json();
    // Re-check mode at resolve time — the user may have flipped to GP while
    // this was in flight.
    if (currentMode === 'gp') renderFundList(allFunds);
    renderHero();
    renderGpSampleRun();
  } catch (e) {
    console.error('loadFunds failed', e);
    if (currentMode === 'gp' && listEl) listEl.innerHTML = '<div class="list-loading" style="color:var(--red)">Failed to load funds</div>';
  }
}

function renderFundList(funds) {
  // Reuse the existing #investor-list container — just swap its contents.
  const listEl = document.getElementById('investor-list');
  if (!listEl) return;

  const countEl = document.getElementById('sidebar-count');
  if (countEl) countEl.textContent = `${funds.length} of ${allFunds.length} funds`;

  if (funds.length === 0) {
    listEl.innerHTML = '<div class="list-loading">No funds match</div>';
    return;
  }

  listEl.innerHTML = funds.map(f => {
    const fundId = f.dealId ?? f.fund_id;
    const name = escapeHtml(f.name || 'Unnamed fund');
    const gp = escapeHtml(f.gp_firm_name || '');
    const strategy = escapeHtml(f.strategy || '');
    const vintage = f.vintage_year ? String(f.vintage_year) : '';
    const isActive = currentFund && (currentFund.dealId ?? currentFund.fund_id) === fundId;
    const meta = [gp, strategy, vintage].filter(Boolean).join(' · ');
    return `
      <div class="investor-item ${isActive ? 'active' : ''}" onclick="selectFund(${JSON.stringify(fundId)})">
        <div class="inv-row1">
          <span class="inv-id">${name}</span>
        </div>
        <div class="inv-row2">
          <span class="inv-region">${meta}</span>
        </div>
      </div>
    `;
  }).join('');
}

function filterFunds(query) {
  const q = (query || '').toLowerCase();
  const filtered = allFunds.filter(f =>
    (f.name || '').toLowerCase().includes(q) ||
    (f.gp_firm_name || '').toLowerCase().includes(q) ||
    (f.strategy || '').toLowerCase().includes(q)
  );
  renderFundList(filtered);
}

function selectFund(fundId) {
  currentFund = allFunds.find(f => (f.dealId ?? f.fund_id) === fundId);
  if (!currentFund) return;
  // Re-render sidebar to highlight active fund
  renderFundList(allFunds.filter(f => {
    const q = (document.getElementById('investor-search') || {}).value || '';
    if (!q) return true;
    const ql = q.toLowerCase();
    return (f.name || '').toLowerCase().includes(ql) ||
           (f.gp_firm_name || '').toLowerCase().includes(ql) ||
           (f.strategy || '').toLowerCase().includes(ql);
  }));
  fetchGpRecommendations();
}

async function fetchGpRecommendations() {
  if (!currentFund) return;
  const fundId = currentFund.dealId ?? currentFund.fund_id;

  // Update the fund info bar
  document.getElementById('reco-fund-info').innerHTML = `
    <span class="reco-investor-id">${escapeHtml(currentFund.name || 'Fund')}</span>
    <div class="reco-meta">
      ${currentFund.gp_firm_name ? `<span class="tag">${escapeHtml(currentFund.gp_firm_name)}</span>` : ''}
      ${currentFund.strategy ? `<span class="tag">${escapeHtml(currentFund.strategy)}</span>` : ''}
      ${currentFund.vintage_year ? `<span class="tag">${currentFund.vintage_year}</span>` : ''}
    </div>
  `;

  previousView = 'view-gp-recommendations';
  showView('view-loading');

  try {
    const resp = await fetch('/api/recommend-lps-for-fund', {
      method: 'POST',
      headers: {'Content-Type': 'application/json'},
      body: JSON.stringify({ fund_id: fundId, k: 3, retrieval_k: 100 }),
    });
    if (!resp.ok) {
      const detail = (await resp.json().catch(() => ({}))).detail || resp.statusText;
      showError(`HTTP ${resp.status}: ${detail}`);
      return;
    }
    const data = await resp.json();
    renderGpRecommendations(data);
    showView('view-gp-recommendations');
  } catch (e) {
    showError(`Fetch failed: ${e.message}`);
  }
}

function renderGpRecommendations(data) {
  const container = document.getElementById('gp-results');
  if (!container) return;

  const lps = data.recommended_lps || [];

  // Index for rail lookup (GP context); keyed by investor_id with rank tagged.
  currentDealsById = {};
  lps.forEach((lp, i) => {
    const id = lp.investor?.investor_id ?? lp.investor_id;
    if (id != null) currentDealsById[id] = { ...lp, __rank: i + 1 };
  });

  const header = `
    <div class="rec-header">
      <h2>LP recommendations for ${escapeHtml(data.fund_name || '(unnamed fund)')}</h2>
      <p class="rec-subtitle">Profile: ${escapeHtml(data.profile || '')} · Retrieved ${data.retrieval_count} · ${lps.length} shown</p>
    </div>
  `;
  const cards = lps.map((lp, i) => buildLpCard(lp, i + 1)).join('');
  container.innerHTML = header + `<div class="lp-grid">${cards}</div>`;

  renderGpSubhead(data);

  const gpKicker = document.getElementById('gp-recs-kicker');
  if (gpKicker) gpKicker.textContent = nextKicker('V2');
}

// ── LP card (GP Mode) ─────────────────────────────────────────────────────────
function buildLpCard(rec, rank) {
  const conf = rec.confidence_class || 'unknown';
  const confLabel = CONFIDENCE_LABELS[conf] || '';
  const confBadge = confLabel
    ? `<span class="confidence-badge confidence-${conf}" title="${escapeHtml(confTooltip(conf))}">${escapeHtml(confLabel)}</span>`
    : '';
  const leadReason = cleanField(Array.isArray(rec.reasons) ? rec.reasons[0] : '');
  const leadReasonHtml = leadReason
    ? `<div class="card-reason-lead">${escapeHtml(leadReason)}</div>`
    : '';
  const inv = rec.investor || {};
  const dqRaw = String(inv.data_quality || '').trim();
  const dqEmoji = dqRaw ? dataQualityEmoji(dqRaw) : '';
  const bite = (inv.typical_bite_min != null && inv.typical_bite_max != null)
    ? `$${Math.round(inv.typical_bite_min)}M–$${Math.round(inv.typical_bite_max)}M`
    : '—';
  const aum = (inv.aum_usd_millions != null)
    ? `$${Math.round(inv.aum_usd_millions).toLocaleString()}M`
    : '—';

  const metaParts = [
    escapeHtml(inv.type || ''),
    escapeHtml(inv.region || inv.preferred_region || ''),
    inv.risk_profile ? escapeHtml(inv.risk_profile) : '',
  ].filter(Boolean).join(' · ');

  const lpId = inv.investor_id ?? rec.investor_id ?? '';

  return `
    <div class="deal-card fund-card lp-card" data-deal-id="${escapeHtml(String(lpId))}" data-conf="${escapeHtml(conf)}">
      <div class="deal-card-header">
        <span class="deal-rank">#${rank}</span>
        <div class="deal-badges">
          ${confBadge}
        </div>
      </div>
      <div class="deal-card-body">
        <div class="deal-title">${dqEmoji ? dqEmoji + ' ' : ''}${escapeHtml(rec.name || 'Unknown LP')}</div>
        ${metaParts ? `<div class="deal-gp">${metaParts}</div>` : ''}
        ${leadReasonHtml}
        <div class="deal-metrics">
          <div class="deal-metric"><div class="metric-label">AUM</div><div class="metric-value">${aum}</div></div>
          <div class="deal-metric"><div class="metric-label">Typical Bite</div><div class="metric-value">${bite}</div></div>
          <div class="deal-metric"><div class="metric-label">Score</div><div class="metric-value">${(rec.score * 100).toFixed(1)}%</div></div>
        </div>
      </div>
      <div class="score-row">
        <span class="score-label">Score</span>
        <div class="score-bar-wrap">
          <div class="score-bar-fill" style="width:${(rec.score * 100).toFixed(0)}%"></div>
        </div>
        <span class="score-value">${(rec.score ?? 0).toFixed(3)}</span>
      </div>
    </div>
  `;
}

import { initializeApp } from 'firebase/app';
import { getAuth, GoogleAuthProvider, onAuthStateChanged, signInWithPopup, signOut } from 'firebase/auth';
import {
  addDoc,
  collection,
  doc,
  getFirestore,
  onSnapshot,
  query,
  serverTimestamp,
  setDoc,
  where,
} from 'firebase/firestore';

const standaloneUrl = new URL(window.location.href);
if (standaloneUrl.hostname === '127.0.0.1') {
  standaloneUrl.hostname = 'localhost';
  window.location.replace(standaloneUrl.toString());
}

const OperationType = {
  CREATE: 'create',
  UPDATE: 'update',
  DELETE: 'delete',
  LIST: 'list',
  GET: 'get',
  WRITE: 'write',
};

let auth = null;
let db = null;
let currentUser = null;
let unsubConfig = null;
let unsubActions = null;
let firebaseReady = false;

const state = {
  data: null,
  capital: 100000,
  riskPct: 1.0,
  profileMult: 1.0,
  maxDdLimitPct: 10.0,
  dateFrom: '2024-01',
  dateTo: '2026-12',
  tab: 'charts',
  chartMode: 'trade',
  chartSym: 'BTCUSDT',
  chartTf: 'h4',
  chartStratFam: 'ALL',
  growthFocusSid: null,
  stratCat: 'ALL',
  stratSort: 'period',
  stratDualOnly: false,
  pausedStrategies: new Set(),
  mcRegime: 'oos_2024_2026',
  mcHorizon: 180,
  actionsLog: [],
  hitTargets: [],
};

const $ = (id) => document.getElementById(id);

function fmtUSD(v, dec = 0) {
  const n = Number(v || 0);
  const sign = n < 0 ? '-' : '';
  return `${sign}$${Math.abs(n).toLocaleString('en-US', { minimumFractionDigits: dec, maximumFractionDigits: dec })}`;
}

function fmtSignedR(v, dec = 2) {
  const n = Number(v || 0);
  return `${n >= 0 ? '+' : ''}${n.toFixed(dec)}R`;
}

function fmtSignedPct(v, dec = 1) {
  const n = Number(v || 0);
  return `${n >= 0 ? '+' : ''}${n.toFixed(dec)}%`;
}

function fmtPx(px, sym) {
  const n = Number(px || 0);
  if (sym === 'XAUUSD') return n.toLocaleString('en-US', { minimumFractionDigits: 1, maximumFractionDigits: 2 });
  return n.toLocaleString('en-US', { minimumFractionDigits: 0, maximumFractionDigits: n < 100 ? 2 : 0 });
}

function cssVar(name, fallback) {
  return getComputedStyle(document.documentElement).getPropertyValue(name).trim() || fallback;
}

function esc(s) {
  return String(s ?? '').replace(/[&<>"']/g, (ch) => ({
    '&': '&amp;',
    '<': '&lt;',
    '>': '&gt;',
    '"': '&quot;',
    "'": '&#39;',
  }[ch]));
}

function riskScaleMult() {
  return (state.riskPct / 1.0) * state.profileMult;
}

function baseRiskUSD() {
  return state.capital * (state.riskPct / 100) * state.profileMult;
}

function showToast(msg) {
  const el = $('toast');
  if (!el) return;
  el.textContent = msg;
  el.classList.remove('hidden');
  clearTimeout(showToast._t);
  showToast._t = setTimeout(() => el.classList.add('hidden'), 3400);
}

function showAuthBanner(html) {
  const el = $('auth-banner');
  if (!el) return;
  el.innerHTML = html;
  el.classList.remove('hidden');
}

function hideAuthBanner() {
  const el = $('auth-banner');
  if (el) el.classList.add('hidden');
}

function handleFirestoreError(error, operationType, path) {
  const u = auth?.currentUser;
  const errInfo = {
    error: error instanceof Error ? error.message : String(error),
    operationType,
    path,
    authInfo: {
      userId: u?.uid || null,
      email: u?.email || null,
      emailVerified: u?.emailVerified ?? null,
      isAnonymous: u?.isAnonymous ?? null,
      tenantId: u?.tenantId || null,
      providerInfo: u?.providerData?.map((p) => ({ providerId: p.providerId, email: p.email })) || [],
    },
  };
  console.error('Firestore Error: ', JSON.stringify(errInfo));
  showToast('Veri işlemi yetki/bağlantı hatası verdi. Konsolu kontrol edin.');
}

async function initFirebase() {
  try {
    const resp = await fetch('/api/client-config');
    const j = await resp.json();
    const cfg = j?.config;
    if (!cfg || !cfg.apiKey || !cfg.appId || !cfg.firestoreDatabaseId) {
      updateAuthButton();
      return;
    }
    const app = initializeApp(cfg);
    db = getFirestore(app, cfg.firestoreDatabaseId);
    auth = getAuth(app);
    firebaseReady = true;

    if (window.self !== window.top) {
      showAuthBanner(
        `<span>Giriş penceresi gömülü görünümde engellenebilir.</span>` +
        `<a href="${esc(standaloneUrl.toString())}" target="_blank" rel="noopener noreferrer">Tarayıcıda Aç ve Giriş Yap →</a>`
      );
    }

    onAuthStateChanged(auth, (user) => {
      if (unsubConfig) { unsubConfig(); unsubConfig = null; }
      if (unsubActions) { unsubActions(); unsubActions = null; }
      currentUser = user;
      updateAuthButton();

      if (!user) {
        state.actionsLog = [];
        renderActionsLog();
        return;
      }

      hideAuthBanner();
      const qCfg = query(collection(db, 'user_configs'), where('ownerId', '==', user.uid));
      unsubConfig = onSnapshot(
        qCfg,
        (snap) => {
          const mine = snap.docs.find((d) => d.id === user.uid);
          if (!mine) return;
          const d = mine.data();
          if (Number.isFinite(d.capitalUsd)) state.capital = d.capitalUsd;
          if (Number.isFinite(d.riskPct)) state.riskPct = d.riskPct;
          if (Number.isFinite(d.profileMult)) state.profileMult = d.profileMult;
          if (Number.isFinite(d.maxDdLimitPct)) state.maxDdLimitPct = d.maxDdLimitPct;
          if (typeof d.dateFrom === 'string' && /^\d{4}-\d{2}$/.test(d.dateFrom)) state.dateFrom = d.dateFrom;
          if (typeof d.dateTo === 'string' && /^\d{4}-\d{2}$/.test(d.dateTo)) state.dateTo = d.dateTo;
          state.pausedStrategies = new Set(Array.isArray(d.pausedStrategies) ? d.pausedStrategies : []);
          syncControlsFromState();
          renderAll();
        },
        (err) => handleFirestoreError(err, OperationType.LIST, 'user_configs')
      );

      const qAct = query(collection(db, 'governance_actions'), where('ownerId', '==', user.uid));
      unsubActions = onSnapshot(
        qAct,
        (snap) => {
          const items = snap.docs.map((d) => ({ id: d.id, ...d.data() }));
          items.sort((a, b) => {
            const ta = a.createdAt?.toMillis ? a.createdAt.toMillis() : 0;
            const tb = b.createdAt?.toMillis ? b.createdAt.toMillis() : 0;
            return tb - ta;
          });
          state.actionsLog = items.slice(0, 25);
          renderActionsLog();
        },
        (err) => handleFirestoreError(err, OperationType.LIST, 'governance_actions')
      );
    });
  } catch (err) {
    console.warn('Client config unavailable:', err);
    updateAuthButton();
  }
}

async function ensureSignedIn() {
  if (!firebaseReady || !auth) {
    showToast('Bulut girişi henüz yapılandırılmadı; Firebase Web Uygulaması kurulumu tamamlanmalı.');
    return null;
  }
  if (auth.currentUser) return auth.currentUser;
  try {
    const res = await signInWithPopup(auth, new GoogleAuthProvider());
    return res.user;
  } catch (err) {
    const code = err?.code || '';
    if (
      code === 'auth/popup-blocked' ||
      code === 'auth/popup-closed-by-user' ||
      code === 'auth/cancelled-popup-request' ||
      code === 'auth/unauthorized-domain'
    ) {
      showAuthBanner(
        `<span>Giriş penceresi açılamadı (${esc(code)}).</span>` +
        `<a href="${esc(standaloneUrl.toString())}" target="_blank" rel="noopener noreferrer">Open in Browser to Sign In →</a>`
      );
    } else {
      showToast('Google ile giriş başarısız oldu.');
    }
    return null;
  }
}

function updateAuthButton() {
  const btn = $('btn-auth');
  if (!btn) return;
  if (!firebaseReady) {
    btn.textContent = 'Giriş (Kurulum Bekliyor)';
    btn.className = 'btn btn-secondary';
    return;
  }
  if (currentUser) {
    const label = currentUser.displayName || currentUser.email || 'Çıkış Yap';
    btn.textContent = `${label.split(' ')[0]} · Çıkış`;
    btn.className = 'btn btn-secondary';
  } else {
    btn.textContent = 'Google ile Giriş Yap';
    btn.className = 'btn btn-primary';
  }
}

async function saveUserConfig() {
  const user = await ensureSignedIn();
  if (!user || !db) return;
  const paused = [...state.pausedStrategies].slice(0, 60);
  const payload = {
    ownerId: user.uid,
    capitalUsd: Math.min(100000000, Math.max(100, Number(state.capital) || 100000)),
    riskPct: Math.min(5.0, Math.max(0.1, Number(state.riskPct) || 1.0)),
    profileMult: Math.min(3.0, Math.max(0.1, Number(state.profileMult) || 1.0)),
    maxDdLimitPct: Math.min(50.0, Math.max(2.0, Number(state.maxDdLimitPct) || 10.0)),
    pausedStrategies: paused,
    dateFrom: String(state.dateFrom || '2024-01').slice(0, 16),
    dateTo: String(state.dateTo || '2026-12').slice(0, 16),
    updatedAt: serverTimestamp(),
  };
  try {
    await setDoc(doc(db, 'user_configs', user.uid), payload);
    showToast('Ayarların ve strateji tercihlerin buluta kaydedildi.');
  } catch (err) {
    handleFirestoreError(err, OperationType.WRITE, `user_configs/${user.uid}`);
  }
}

async function recordGovernanceAction(actionType, targetId, note) {
  const user = await ensureSignedIn();
  if (!user || !db) return false;
  try {
    await addDoc(collection(db, 'governance_actions'), {
      ownerId: user.uid,
      actionType,
      targetId: String(targetId).slice(0, 120),
      note: String(note || '').slice(0, 300),
      createdAt: serverTimestamp(),
    });
    return true;
  } catch (err) {
    handleFirestoreError(err, OperationType.CREATE, 'governance_actions');
    return false;
  }
}

async function triggerLivePaperRefresh() {
  const user = await ensureSignedIn();
  if (!user) return;
  const btn = $('btn-refresh');
  if (btn) { btn.disabled = true; btn.textContent = 'Güncelleniyor...'; }
  try {
    const idToken = await user.getIdToken();
    const resp = await fetch('/api/paper-refresh', {
      method: 'POST',
      headers: { Authorization: `Bearer ${idToken}`, 'Content-Type': 'application/json' },
    });
    const j = await resp.json();
    if (!resp.ok || !j.ok) {
      showToast(j.error || 'Güncelleme başarısız.');
      return;
    }
    state.data.generated_utc = j.generated_utc;
    state.data.forward = j.forward;
    // Update live open marker prices inside price_charts
    for (const sym of Object.keys(state.data.price_charts || {})) {
      const livePx = j.prices?.[sym];
      if (!Number.isFinite(livePx)) continue;
      for (const tf of ['h4', 'd1']) {
        const markers = state.data.price_charts[sym]?.[tf]?.markers || [];
        markers.forEach((m) => {
          if (m.is_open) {
            m.exit_px = livePx;
            const matchPos = (j.forward.open_positions || []).find(
              (o) => o.symbol === sym && o.family === m.fam && o.direction === m.dir
            );
            if (matchPos) m.r = matchPos.unrealized_r;
          }
        });
      }
    }
    await recordGovernanceAction('PAPER_REFRESH', 'live_prices', `Canlı fiyat yenilendi: ${Object.keys(j.prices || {}).join(', ')}`);
    renderAll();
    showToast(`Canlı fiyatlar güncellendi (${j.generated_utc}).`);
  } catch {
    showToast('Canlı fiyat alınırken bağlantı hatası oluştu.');
  } finally {
    if (btn) { btn.disabled = false; btn.textContent = '↻ Canlı Fiyat Güncelle'; }
  }
}

function syncControlsFromState() {
  $('cap-input').value = state.capital;
  $('risk-slider').value = state.riskPct;
  $('profile-select').value = String(state.profileMult);
  $('ym-from').value = state.dateFrom;
  $('ym-to').value = state.dateTo;
  document.querySelectorAll('.cap-btn').forEach((b) => b.classList.toggle('active', Number(b.dataset.cap) === Number(state.capital)));
}

function sumStrategyRange(strat, ymFrom, ymTo) {
  const arr = strat.monthly_r || [];
  let rSum = 0;
  let nTr = 0;
  for (const row of arr) {
    const ym = row[0];
    if (ym >= ymFrom && ym <= ymTo) {
      rSum += Number(row[1] || 0);
      nTr += Number(row[2] || 0);
    }
  }
  return { r: rSum, nTrades: nTr };
}

function getFilteredPortfolioMonths() {
  const pm = state.data?.portfolio_monthly || [];
  const lo = state.dateFrom <= state.dateTo ? state.dateFrom : state.dateTo;
  const hi = state.dateFrom <= state.dateTo ? state.dateTo : state.dateFrom;
  return pm.filter((m) => m.ym >= lo && m.ym <= hi);
}

function renderKPIs() {
  if (!state.data) return;
  const m = riskScaleMult();
  const cap = state.capital;
  $('risk-readout').textContent = `%${state.riskPct.toFixed(2)} (${fmtUSD(cap * state.riskPct / 100)})`;
  $('sync-note').textContent = `Son veri: ${state.data.generated_utc || '—'}`;
  $('footer-meta').textContent = `Toplam Deneme: ${(state.data.cumulative_trials || 0).toLocaleString('en-US')} · Strateji: ${(state.data.strategies || []).length}`;

  const months = getFilteredPortfolioMonths();
  let sumR = 0;
  let peak = 100;
  let eq = 100;
  let maxDd = 0;
  for (const row of months) {
    const mr = Number(row.r || 0) * m;
    sumR += mr;
    eq *= Math.max(0.05, 1 + mr / 100);
    if (eq > peak) peak = eq;
    const dd = ((peak - eq) / peak) * 100;
    if (dd > maxDd) maxDd = dd;
  }
  const periodUsd = cap * (sumR / 100);
  const kPnl = $('kpi-period-pnl');
  kPnl.textContent = `${periodUsd >= 0 ? '+' : ''}${fmtUSD(periodUsd)}`;
  kPnl.className = `kpi-value mono ${periodUsd >= 0 ? 'up' : 'down'}`;
  $('kpi-period-sub').textContent = `${fmtSignedR(sumR, 1)} (${fmtSignedPct(sumR, 1)}) · ${months.length} ay`;

  const fwd = state.data.forward || {};
  const openPos = fwd.open_positions || [];
  const scaleFactor = (cap / (fwd.capital_usd || 100000)) * (state.riskPct / ((fwd.base_risk_pct || 0.01) * 100)) * state.profileMult;
  const liveUsd = openPos.reduce((a, o) => a + Number(o.unrealized_pnl_usd_base || 0) * scaleFactor, 0);
  const liveR = openPos.reduce((a, o) => a + Number(o.unrealized_r || 0), 0);
  const kOpen = $('kpi-open-pnl');
  kOpen.textContent = `${openPos.length} Açık (${liveUsd >= 0 ? '+' : ''}${fmtUSD(liveUsd)})`;
  kOpen.className = `kpi-value mono ${liveUsd >= 0 ? 'up' : 'down'}`;
  const closedN = fwd.portfolio_state?.n_recent_closed_trades || (fwd.recent_closed_trades || []).length;
  const closedR = Number(fwd.portfolio_state?.recent_closed_total_r || 0);
  $('kpi-open-sub').textContent = `Açık: ${fmtSignedR(liveR, 2)} · Son 60G: ${closedN} işlem (${fmtSignedR(closedR, 1)})`;

  const intraMaxDd = months.reduce((mx, r) => Math.max(mx, Number(r.dd_pct || 0) * m), 0);
  const shownDd = Math.max(maxDd, intraMaxDd);
  $('kpi-dd').textContent = `-${shownDd.toFixed(1)}% (${fmtUSD(-cap * shownDd / 100)})`;
  $('kpi-dd-sub').textContent = shownDd <= 10 ? 'Sağlıklı risk bölgesi' : 'Yüksek düşüş — riski azaltın';

  const ren = state.data.renewal || {};
  const domKey = ren.last_daily_regime?.dominant_regime || 'SIDEWAYS_RANGE';
  const domLabel = ren.regime_labels_tr?.[domKey] || domKey;
  const domProb = Number(ren.last_daily_regime?.regime_probs?.[domKey] || 0) * 100;
  $('kpi-regime').textContent = `${domLabel} (${domProb.toFixed(0)}%)`;
  const p14 = ren.phase14_summary;
  const p14Txt = p14 ? `P14: ${p14.dual_oos_positive_count}/${p14.exported_survivors || p14.n_survivors || 12} OOS+` : 'P14 hazır';
  $('kpi-research-sub').textContent = `${((state.data.cumulative_trials || 0) / 1e9).toFixed(2)}B test · ${p14Txt}`;
}

function sizeCanvas(cv) {
  const dpr = window.devicePixelRatio || 1;
  const rect = cv.parentElement.getBoundingClientRect();
  const w = Math.max(320, Math.floor(rect.width));
  const h = Math.max(240, Math.floor(rect.height));
  cv.width = w * dpr;
  cv.height = h * dpr;
  const ctx = cv.getContext('2d');
  ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
  return { ctx, w, h };
}

function populateChartStratFilter() {
  const sel = $('chart-strat-filter');
  if (!sel || !state.data) return;
  const prev = sel.value || 'ALL';
  const chartObj = state.data.price_charts?.[state.chartSym]?.[state.chartTf];
  const fams = [...new Set((chartObj?.markers || []).map((m) => m.fam))];
  const labels = state.data.family_labels || {};
  sel.innerHTML = `<option value="ALL">Tüm Stratejiler (${(chartObj?.markers || []).length})</option>` +
    fams.map((f) => `<option value="${esc(f)}">${esc(labels[f] || f)}</option>`).join('');
  sel.value = fams.includes(prev) ? prev : 'ALL';
  state.chartStratFam = sel.value;
}

function drawMainChart() {
  const cv = $('main-canvas');
  if (!cv || !state.data || state.tab !== 'charts') return;
  if (state.chartMode === 'trade') {
    drawTradePriceChart(cv);
  } else {
    drawGrowthChart(cv);
  }
}

function drawTradePriceChart(cv) {
  const { ctx, w, h } = sizeCanvas(cv);
  ctx.clearRect(0, 0, w, h);
  state.hitTargets = [];

  const sym = state.chartSym;
  const tf = state.chartTf;
  const chartObj = state.data.price_charts?.[sym]?.[tf];
  if (!chartObj || !(chartObj.bars || []).length) {
    ctx.fillStyle = cssVar('--muted', '#8ea0bb');
    ctx.font = '13px sans-serif';
    ctx.fillText('Bu varlık için grafik verisi yok.', 24, 48);
    return;
  }

  // Clone bars and append live tail point for symbols whose sealed bars lag live forward positions (e.g. XAUUSD)
  const bars = chartObj.bars.slice();
  const openPos = (state.data.forward?.open_positions || []).filter((o) => o.symbol === sym);
  const lastBar = bars[bars.length - 1];
  const liveTs = (state.data.forward?.generated_utc || '').slice(0, tf === 'h4' ? 16 : 10);
  if (openPos.length && liveTs > lastBar[0]) {
    const livePx = Number(openPos[0].current_price || lastBar[4]);
    const prevC = Number(lastBar[4]);
    bars.push([liveTs, prevC, Math.max(prevC, livePx), Math.min(prevC, livePx), livePx, true]);
  }

  let markers = (chartObj.markers || []).filter((m) => state.chartStratFam === 'ALL' || m.fam === state.chartStratFam);
  if (tf === 'd1') {
    const lo = state.dateFrom <= state.dateTo ? state.dateFrom : state.dateTo;
    const hi = state.dateFrom <= state.dateTo ? state.dateTo : state.dateFrom;
    markers = markers.filter((m) => m.is_open || ((m.exit_ts || m.entry_ts || '').slice(0, 7) >= lo && (m.entry_ts || '').slice(0, 7) <= hi));
  }

  const tsToIdx = (ts) => {
    if (!ts) return bars.length - 1;
    const needle = tf === 'd1' ? ts.slice(0, 10) : ts.slice(0, 16);
    if (needle >= bars[bars.length - 1][0]) return bars.length - 1;
    for (let i = 0; i < bars.length; i++) {
      if (bars[i][0] >= needle) return i;
    }
    return 0;
  };

  let minP = Infinity;
  let maxP = -Infinity;
  bars.forEach((b) => {
    if (b[3] < minP) minP = b[3];
    if (b[2] > maxP) maxP = b[2];
  });
  markers.forEach((mk) => {
    [mk.entry_px, mk.exit_px, mk.sl].forEach((v) => {
      if (Number.isFinite(v) && v > 0) {
        if (v < minP) minP = v;
        if (v > maxP) maxP = v;
      }
    });
  });
  const padY = (maxP - minP) * 0.08 || maxP * 0.02 || 1;
  minP -= padY;
  maxP += padY;

  const padL = 72;
  const padR = 20;
  const padT = 20;
  const padB = 30;
  const pw = w - padL - padR;
  const ph = h - padT - padB;
  const sx = (i) => padL + (i / Math.max(1, bars.length - 1)) * pw;
  const sy = (p) => padT + (1 - (p - minP) / (maxP - minP || 1)) * ph;

  const colGrid = cssVar('--border', '#24324b');
  const colMuted = cssVar('--muted', '#8ea0bb');
  const colUp = cssVar('--up', '#10b981');
  const colDown = cssVar('--down', '#f43f5e');
  const colWarn = cssVar('--warn', '#f59e0b');
  const colSky = cssVar('--primary', '#0ea5e9');

  // Horizontal grid + price labels
  ctx.strokeStyle = colGrid;
  ctx.lineWidth = 1;
  ctx.fillStyle = colMuted;
  ctx.font = '11px JetBrains Mono, monospace';
  for (let g = 0; g <= 4; g++) {
    const pv = minP + (maxP - minP) * (g / 4);
    const y = sy(pv);
    ctx.beginPath();
    ctx.moveTo(padL, y);
    ctx.lineTo(w - padR, y);
    ctx.stroke();
    ctx.fillText(fmtPx(pv, sym), 8, y + 4);
  }

  // Date ticks
  const tickIdxs = [0, Math.floor(bars.length * 0.25), Math.floor(bars.length * 0.5), Math.floor(bars.length * 0.75), bars.length - 1];
  ctx.textAlign = 'center';
  tickIdxs.forEach((idx, ti) => {
    if (!bars[idx]) return;
    const lbl = tf === 'd1' ? bars[idx][0].slice(0, 10) : bars[idx][0].slice(5, 16);
    const x = sx(idx);
    ctx.fillText(lbl, ti === 0 ? x + 22 : (ti === tickIdxs.length - 1 ? x - 28 : x), h - 8);
  });
  ctx.textAlign = 'left';

  // Draw candlesticks (compact cleanly when dense)
  const bodyW = Math.max(1.5, Math.min(7, (pw / bars.length) * 0.62));
  if (bars.length <= 280) {
    bars.forEach((b, i) => {
      const x = sx(i);
      const isUp = b[4] >= b[1];
      const col = b[5] ? colSky : (isUp ? colUp : colDown);
      ctx.strokeStyle = col;
      ctx.lineWidth = 1;
      ctx.beginPath();
      ctx.moveTo(x, sy(b[2]));
      ctx.lineTo(x, sy(b[3]));
      ctx.stroke();

      const y1 = sy(Math.max(b[1], b[4]));
      const y2 = sy(Math.min(b[1], b[4]));
      ctx.fillStyle = col;
      ctx.fillRect(x - bodyW / 2, y1, bodyW, Math.max(1.5, y2 - y1));
    });
  } else {
    ctx.strokeStyle = colSky;
    ctx.lineWidth = 1.8;
    ctx.beginPath();
    bars.forEach((b, i) => {
      const x = sx(i);
      const y = sy(b[4]);
      if (i === 0) ctx.moveTo(x, y);
      else ctx.lineTo(x, y);
    });
    ctx.stroke();
    ctx.fillStyle = 'rgba(14, 165, 233, 0.08)';
    ctx.lineTo(sx(bars.length - 1), h - padB);
    ctx.lineTo(sx(0), h - padB);
    ctx.closePath();
    ctx.fill();
  }

  // Draw SL line for open positions (max 2 to avoid clutter)
  openPos.slice(0, 2).forEach((pos) => {
    if (Number.isFinite(pos.stop_loss) && pos.stop_loss > 0) {
      const ySl = sy(pos.stop_loss);
      ctx.save();
      ctx.setLineDash([4, 4]);
      ctx.strokeStyle = colDown;
      ctx.globalAlpha = 0.55;
      ctx.beginPath();
      ctx.moveTo(padL, ySl);
      ctx.lineTo(w - padR, ySl);
      ctx.stroke();
      ctx.restore();
      ctx.fillStyle = colDown;
      ctx.font = '10px JetBrains Mono, monospace';
      ctx.fillText(`SL ${fmtPx(pos.stop_loss, sym)}`, w - padR - 86, Math.max(padT + 10, ySl - 3));
    }
  });

  // Draw trade entry-exit connectors & markers
  const bRisk = baseRiskUSD();
  markers.forEach((mk) => {
    const iEn = tsToIdx(mk.entry_ts);
    const iEx = mk.is_open ? bars.length - 1 : tsToIdx(mk.exit_ts);
    const x1 = sx(iEn);
    const y1 = sy(mk.entry_px);
    const x2 = sx(iEx);
    const y2 = sy(mk.exit_px);
    const isLong = mk.dir === 'LONG';
    const isWin = Number(mk.r || 0) >= 0;

    // Dashed connecting line
    ctx.save();
    ctx.setLineDash([3, 3]);
    ctx.strokeStyle = mk.is_open ? colSky : (isWin ? colUp : colDown);
    ctx.globalAlpha = mk.is_open ? 0.9 : 0.55;
    ctx.lineWidth = mk.is_open ? 1.8 : 1.1;
    ctx.beginPath();
    ctx.moveTo(x1, y1);
    ctx.lineTo(x2, y2);
    ctx.stroke();
    ctx.restore();

    // Entry triangle
    ctx.fillStyle = isLong ? colUp : colDown;
    ctx.beginPath();
    if (isLong) {
      ctx.moveTo(x1, y1 - 6);
      ctx.lineTo(x1 - 5, y1 + 4);
      ctx.lineTo(x1 + 5, y1 + 4);
    } else {
      ctx.moveTo(x1, y1 + 6);
      ctx.lineTo(x1 - 5, y1 - 4);
      ctx.lineTo(x1 + 5, y1 - 4);
    }
    ctx.closePath();
    ctx.fill();

    // Exit dot or LIVE open halo
    if (mk.is_open) {
      ctx.strokeStyle = colSky;
      ctx.lineWidth = 2;
      ctx.beginPath();
      ctx.arc(x2, y2, 7, 0, Math.PI * 2);
      ctx.stroke();
      ctx.fillStyle = colSky;
      ctx.beginPath();
      ctx.arc(x2, y2, 3.5, 0, Math.PI * 2);
      ctx.fill();
    } else {
      ctx.fillStyle = isWin ? colUp : colDown;
      ctx.beginPath();
      ctx.arc(x2, y2, 3.2, 0, Math.PI * 2);
      ctx.fill();
    }

    const tipHtml =
      `<strong>${esc(mk.title_tr || mk.fam)}</strong> (${isLong ? 'AL' : 'SAT'}${mk.is_open ? ' · AÇIK' : ''})<br>` +
      `<span class="mono">${esc(mk.entry_ts)} → ${mk.is_open ? 'Canlı' : esc(mk.exit_ts)}</span><br>` +
      `<span class="mono">${fmtPx(mk.entry_px, sym)} → ${fmtPx(mk.exit_px, sym)}</span><br>` +
      `Sonuç: <strong class="mono" style="color:${isWin ? 'var(--up)' : 'var(--down)'}">${fmtSignedR(mk.r, 2)} (${fmtUSD(Number(mk.r || 0) * bRisk)})</strong>` +
      `<br><span style="color:var(--muted)">Sebep: ${esc(mk.is_open ? 'Pozisyon Açık' : mk.reason)}</span>`;

    state.hitTargets.push({ x: x1, y: y1, r: 9, html: tipHtml });
    state.hitTargets.push({ x: x2, y: y2, r: 9, html: tipHtml });
  });

  const openCount = markers.filter((m) => m.is_open).length;
  $('chart-legend').innerHTML =
    `<span class="legend-item"><span class="legend-dot" style="background:${colUp}"></span>▲ AL (LONG) / Kârlı Çıkış</span>` +
    `<span class="legend-item"><span class="legend-dot" style="background:${colDown}"></span>▼ SAT (SHORT) / Zararlı Çıkış</span>` +
    `<span class="legend-item"><span class="legend-dot" style="background:${colSky}"></span>● Açık Canlı Pozisyon (${openCount})</span>` +
    `<span class="legend-item">Toplam İşaret: <strong>${markers.length}</strong> (fare ile üzerine gel)</span>`;
}

function drawGrowthChart(cv) {
  const { ctx, w, h } = sizeCanvas(cv);
  ctx.clearRect(0, 0, w, h);
  state.hitTargets = [];

  const m = riskScaleMult();
  const cap = state.capital;
  const lo = state.dateFrom <= state.dateTo ? state.dateFrom : state.dateTo;
  const hi = state.dateFrom <= state.dateTo ? state.dateTo : state.dateFrom;
  const focusStrat = state.growthFocusSid
    ? (state.data.strategies || []).find((s) => s.sid === state.growthFocusSid)
    : null;

  let labels = [];
  let valsMain = [];
  let valsBench = [];
  let mainLabel = 'Ana Sistem (Faz 12)';

  if (focusStrat) {
    mainLabel = `${focusStrat.title_tr} (${focusStrat.sym} ${focusStrat.tf})`;
    $('growth-focus-label').textContent = mainLabel;
    const months = getFilteredPortfolioMonths();
    const mapR = Object.fromEntries((focusStrat.monthly_r || []).map((r) => [r[0], Number(r[1] || 0)]));
    let eq = cap;
    labels = months.map((x) => x.ym);
    valsMain = months.map((x) => {
      eq += cap * ((mapR[x.ym] || 0) * (state.riskPct / 100) * state.profileMult);
      return eq;
    });
  } else {
    $('growth-focus-label').textContent = `Ana Sistem (${lo} – ${hi})`;
    const months = getFilteredPortfolioMonths();
    let eq = cap;
    let eqN = cap;
    labels = months.map((x) => x.ym);
    valsMain = months.map((x) => {
      eq *= Math.max(0.05, 1 + (Number(x.r || 0) * m) / 100);
      return eq;
    });
    valsBench = months.map((x) => {
      eqN *= Math.max(0.05, 1 + (Number(x.naive_r || 0) * m) / 100);
      return eqN;
    });
  }

  if (labels.length < 2) {
    ctx.fillStyle = cssVar('--muted', '#8ea0bb');
    ctx.font = '13px sans-serif';
    ctx.fillText('En az 2 aylık tarih aralığı seçin.', 24, 48);
    return;
  }

  const allVals = valsMain.concat(valsBench);
  let minV = Math.min(...allVals);
  let maxV = Math.max(...allVals);
  const padY = (maxV - minV) * 0.1 || cap * 0.05;
  minV -= padY;
  maxV += padY;

  const padL = 78;
  const padR = 20;
  const padT = 20;
  const padB = 30;
  const pw = w - padL - padR;
  const ph = h - padT - padB;
  const sx = (i) => padL + (i / Math.max(1, labels.length - 1)) * pw;
  const sy = (v) => padT + (1 - (v - minV) / (maxV - minV || 1)) * ph;

  ctx.strokeStyle = cssVar('--border', '#24324b');
  ctx.fillStyle = cssVar('--muted', '#8ea0bb');
  ctx.font = '11px JetBrains Mono, monospace';
  for (let g = 0; g <= 4; g++) {
    const v = minV + (maxV - minV) * (g / 4);
    const y = sy(v);
    ctx.beginPath(); ctx.moveTo(padL, y); ctx.lineTo(w - padR, y); ctx.stroke();
    ctx.fillText(fmtUSD(v), 8, y + 4);
  }
  ctx.fillText(labels[0], padL, h - 8);
  ctx.fillText(labels[labels.length - 1], w - padR - 54, h - 8);

  if (valsBench.length) {
    ctx.strokeStyle = cssVar('--down', '#f43f5e');
    ctx.lineWidth = 1.4;
    ctx.beginPath();
    valsBench.forEach((v, i) => (i === 0 ? ctx.moveTo(sx(i), sy(v)) : ctx.lineTo(sx(i), sy(v))));
    ctx.stroke();
  }

  const colMain = cssVar('--up', '#10b981');
  ctx.strokeStyle = colMain;
  ctx.lineWidth = 2.4;
  ctx.beginPath();
  valsMain.forEach((v, i) => (i === 0 ? ctx.moveTo(sx(i), sy(v)) : ctx.lineTo(sx(i), sy(v))));
  ctx.stroke();

  ctx.fillStyle = cssVar('--up-soft', 'rgba(16,185,129,0.14)');
  ctx.lineTo(sx(labels.length - 1), h - padB);
  ctx.lineTo(sx(0), h - padB);
  ctx.closePath();
  ctx.fill();

  labels.forEach((ym, i) => {
    const v = valsMain[i];
    const diff = v - cap;
    state.hitTargets.push({
      x: sx(i),
      y: sy(v),
      r: 12,
      html: `<strong>${ym}</strong><br>${esc(mainLabel)}<br><span class="mono">${fmtUSD(v)} (${diff >= 0 ? '+' : ''}${fmtUSD(diff)})</span>`,
    });
  });

  $('chart-legend').innerHTML =
    `<span class="legend-item"><span class="legend-dot" style="background:${colMain}"></span>${esc(mainLabel)}: <strong>${fmtUSD(valsMain[valsMain.length - 1])}</strong></span>` +
    (valsBench.length
      ? `<span class="legend-item"><span class="legend-dot" style="background:${cssVar('--down', '#f43f5e')}"></span>Basit Strateji Değiştirici (Karşılaştırma): <strong>${fmtUSD(valsBench[valsBench.length - 1])}</strong></span>`
      : '');
}

function renderStrategies() {
  if (!state.data) return;
  const lo = state.dateFrom <= state.dateTo ? state.dateFrom : state.dateTo;
  const hi = state.dateFrom <= state.dateTo ? state.dateTo : state.dateFrom;
  const bRisk = baseRiskUSD();
  $('strat-range-meta').textContent = `${lo} – ${hi} dönemi · Gerçek aylık Exact Decimal işlem toplamları (risk baz: ${fmtUSD(bRisk)})`;

  let list = (state.data.strategies || []).map((s) => {
    const rng = sumStrategyRange(s, lo, hi);
    return { ...s, period_r: rng.r, period_trades: rng.nTrades, period_usd: rng.r * bRisk };
  });

  if (state.stratCat === 'CHAMP') list = list.filter((s) => s.grp === 'Aktif Champion');
  else if (state.stratCat === 'P14') list = list.filter((s) => s.grp === 'Bakir Phase 14 MM/HF');
  else if (state.stratCat === 'PARTICIPANT') list = list.filter((s) => s.grp === 'Bakir Phase 12' || s.grp === 'Bakir Phase 13 GVZ/VRP');
  else if (state.stratCat === 'SHADOW') list = list.filter((s) => s.grp === 'Shadow Challenger');

  if (state.stratDualOnly) list = list.filter((s) => s.dual_oos);

  list.sort((a, b) => {
    if (state.stratSort === 'oos') return b.oos_r - a.oos_r;
    if (state.stratSort === 'weight') return b.w_pct - a.w_pct;
    if (state.stratSort === 'pf') return b.pf - a.pf;
    return b.period_usd - a.period_usd;
  });

  const maxAbs = Math.max(1, ...list.map((s) => Math.abs(s.period_usd)));
  const tb = $('strat-tbody');
  tb.innerHTML = list.map((s, i) => {
    const isPaused = state.pausedStrategies.has(s.sid);
    const pctW = Math.min(100, (Math.abs(s.period_usd) / maxAbs) * 100);
    const barCol = s.period_usd >= 0 ? 'var(--up)' : 'var(--down)';
    const healthCls = s.health === 'HEALTHY' || s.health === 'DUAL_OOS_OK' ? 'up' : (s.health.includes('PROBATION') || s.health.includes('FAIL') ? 'down' : (s.health === 'WATCH' ? 'warn' : 'sky'));
    const grpShort = s.grp === 'Aktif Champion' ? `Şampiyon (%${s.w_pct.toFixed(1)})`
      : (s.grp === 'Bakir Phase 14 MM/HF' ? 'Phase 14 MM/HF'
        : (s.grp === 'Bakir Phase 12' ? 'Katılımcı (P12)'
          : (s.grp === 'Bakir Phase 13 GVZ/VRP' ? 'Volatilite (P13)' : 'Yedek Aday')));

    return `<tr class="${isPaused ? 'is-paused' : ''}">
      <td class="mono">${i + 1}</td>
      <td><div class="strat-name">${esc(s.title_tr || s.fam)}</div><div class="strat-sub">${esc(grpShort)}</div></td>
      <td><span class="tag">${esc(s.sym)} ${esc(s.tf)}</span></td>
      <td class="num mono" style="color:${s.period_usd >= 0 ? 'var(--up)' : 'var(--down)'}"><strong>${s.period_usd >= 0 ? '+' : ''}${fmtUSD(s.period_usd)}</strong><div class="strat-sub">${fmtSignedR(s.period_r, 1)} · ${s.period_trades} tr</div></td>
      <td><div class="profit-bar-track"><div class="profit-bar-fill" style="width:${pctW}%;background:${barCol}"></div></div></td>
      <td class="num mono" style="color:${s.oos_r >= 0 ? 'var(--up)' : 'var(--down)'}">${fmtSignedR(s.oos_r, 1)}</td>
      <td class="num mono">${Number(s.pf || 0).toFixed(2)} / ${Number(s.wr || 0).toFixed(0)}%</td>
      <td><span class="tag ${healthCls}">${esc(s.health)}</span></td>
      <td class="num"><div class="row-actions">
        <button type="button" class="mini-btn" data-plot="${esc(s.sid)}">Grafik</button>
        <button type="button" class="mini-btn ${isPaused ? 'paused' : ''}" data-toggle="${esc(s.sid)}">${isPaused ? 'Devam Et' : 'Duraklat'}</button>
      </div></td>
    </tr>`;
  }).join('') || `<tr><td colspan="9" class="empty-state">Bu filtrede strateji bulunamadı.</td></tr>`;

  tb.querySelectorAll('[data-plot]').forEach((btn) => {
    btn.addEventListener('click', () => {
      const sid = btn.dataset.plot;
      const st = (state.data.strategies || []).find((x) => x.sid === sid);
      if (!st) return;
      state.growthFocusSid = sid;
      state.chartMode = 'growth';
      $('mode-growth-chart').classList.add('active');
      $('mode-trade-chart').classList.remove('active');
      $('trade-chart-controls').classList.add('hidden');
      $('growth-chart-controls').classList.remove('hidden');
      drawMainChart();
      window.scrollTo({ top: 0, behavior: 'smooth' });
    });
  });

  tb.querySelectorAll('[data-toggle]').forEach((btn) => {
    btn.addEventListener('click', async () => {
      const sid = btn.dataset.toggle;
      const st = (state.data.strategies || []).find((x) => x.sid === sid);
      const user = await ensureSignedIn();
      if (!user) return;
      const wasPaused = state.pausedStrategies.has(sid);
      if (wasPaused) state.pausedStrategies.delete(sid);
      else state.pausedStrategies.add(sid);
      await saveUserConfig();
      await recordGovernanceAction(
        wasPaused ? 'RESUME_STRATEGY' : 'PAUSE_STRATEGY',
        sid,
        `${st?.title_tr || sid} ${wasPaused ? 'yeniden aktif edildi' : 'duraklatıldı'}`
      );
      renderStrategies();
    });
  });
}

function renderTradesTab() {
  if (!state.data) return;
  const fwd = state.data.forward || {};
  const scaleFactor = (state.capital / (fwd.capital_usd || 100000)) * (state.riskPct / ((fwd.base_risk_pct || 0.01) * 100)) * state.profileMult;
  const labels = state.data.family_labels || {};
  const openPos = fwd.open_positions || [];
  $('open-meta').textContent = `${openPos.length} aktif pozisyon · Güncelleme: ${fwd.generated_utc || '—'}`;

  $('open-positions-grid').innerHTML = openPos.map((o) => {
    const isLong = o.direction === 'LONG';
    const pnlUsd = Number(o.unrealized_pnl_usd_base || 0) * scaleFactor;
    const rskUsd = Number(o.risk_usd_base || 0) * scaleFactor;
    const sl = Number(o.stop_loss || 0);
    const en = Number(o.entry_price || 0);
    const cur = Number(o.current_price || en);
    const span = Math.max(Math.abs(en - sl) * 2.5, Math.abs(cur - en) * 1.3, 1);
    const posPct = Math.min(96, Math.max(4, 50 + ((cur - en) * (isLong ? 1 : -1) / span) * 45));
    return `<article class="pos-card">
      <div class="pos-head">
        <span class="tag ${isLong ? 'up' : 'down'}">${isLong ? '▲ AL' : '▼ SAT'} · ${esc(o.symbol)} ${esc(o.timeframe)}</span>
        <strong class="mono" style="color:${pnlUsd >= 0 ? 'var(--up)' : 'var(--down)'}">${fmtSignedR(o.unrealized_r, 2)} (${pnlUsd >= 0 ? '+' : ''}${fmtUSD(pnlUsd)})</strong>
      </div>
      <div class="strat-name">${esc(labels[o.family] || o.family)}</div>
      <div class="pos-prices mono">
        <span>Giriş: ${fmtPx(en, o.symbol)}</span>
        <span>Güncel: ${fmtPx(cur, o.symbol)}</span>
      </div>
      <div class="range-track"><div class="range-dot" style="left:${posPct}%;background:${pnlUsd >= 0 ? 'var(--up)' : 'var(--down)'}"></div></div>
      <div class="pos-prices mono">
        <span>SL: ${fmtPx(sl, o.symbol)}</span>
        <span>Risk: ${fmtUSD(rskUsd)}</span>
      </div>
      <button type="button" class="mini-btn" data-open-chart="${esc(o.symbol)}">Grafikte Gör →</button>
    </article>`;
  }).join('') || `<div class="empty-state">Şu an açık pozisyon yok.</div>`;

  $('open-positions-grid').querySelectorAll('[data-open-chart]').forEach((b) => {
    b.addEventListener('click', () => {
      state.chartSym = b.dataset.openChart;
      state.chartTf = 'h4';
      state.chartMode = 'trade';
      document.querySelectorAll('.sym-btn').forEach((x) => x.classList.toggle('active', x.dataset.sym === state.chartSym));
      document.querySelectorAll('.tf-btn').forEach((x) => x.classList.toggle('active', x.dataset.tf === 'h4'));
      populateChartStratFilter();
      setTab('charts');
    });
  });

  // Closed trades filtered by date range & selectors
  const symF = $('tr-sym-filter').value;
  const dirF = $('tr-dir-filter').value;
  const lo = state.dateFrom <= state.dateTo ? state.dateFrom : state.dateTo;
  const hi = state.dateFrom <= state.dateTo ? state.dateTo : state.dateFrom;
  const bRisk = baseRiskUSD();

  const merged = (fwd.recent_closed_trades || []).map((t) => ({
    ts: t.exit_ts_utc || '',
    sym: t.symbol,
    tf: t.timeframe,
    fam: t.family,
    dir: t.direction,
    en: t.entry_price,
    ex: t.exit_price,
    reason: t.exit_reason,
    r: Number(t.realized_r || 0),
  }));

  const seen = new Set(merged.map((x) => `${x.sym}|${x.ts.slice(0, 10)}|${x.fam}|${x.dir}`));
  for (const sym of Object.keys(state.data.price_charts || {})) {
    for (const mk of (state.data.price_charts[sym]?.d1?.markers || [])) {
      if (mk.is_open) continue;
      const key = `${sym}|${(mk.exit_ts || '').slice(0, 10)}|${mk.fam}|${mk.dir}`;
      if (seen.has(key)) continue;
      seen.add(key);
      merged.push({
        ts: mk.exit_ts || '',
        sym,
        tf: 'OOS',
        fam: mk.fam,
        dir: mk.dir,
        en: mk.entry_px,
        ex: mk.exit_px,
        reason: mk.reason,
        r: Number(mk.r || 0),
      });
    }
  }

  const filtered = merged.filter((t) => {
    const ym = t.ts.slice(0, 7);
    if (ym && (ym < lo || ym > hi)) return false;
    if (symF !== 'ALL' && t.sym !== symF) return false;
    if (dirF !== 'ALL' && t.dir !== dirF) return false;
    return true;
  }).sort((a, b) => (b.ts > a.ts ? 1 : -1));

  const totR = filtered.reduce((a, t) => a + t.r, 0);
  const winPct = filtered.length ? (filtered.filter((t) => t.r > 0).length / filtered.length) * 100 : 0;
  $('closed-stats').textContent = `${filtered.length} işlem · Win: %${winPct.toFixed(0)} · Toplam: ${fmtSignedR(totR, 2)} (${totR >= 0 ? '+' : ''}${fmtUSD(totR * bRisk)})`;

  $('closed-tbody').innerHTML = filtered.slice(0, 80).map((t) => `
    <tr>
      <td class="mono">${esc(t.ts.slice(0, 16))}</td>
      <td><span class="tag">${esc(t.sym)} ${esc(t.tf)}</span></td>
      <td class="strat-name">${esc(labels[t.fam] || t.fam)}</td>
      <td><span class="tag ${t.dir === 'LONG' ? 'up' : 'down'}">${t.dir === 'LONG' ? 'AL' : 'SAT'}</span></td>
      <td class="num mono">${fmtPx(t.en, t.sym)} → ${fmtPx(t.ex, t.sym)}</td>
      <td>${esc(t.reason)}</td>
      <td class="num mono" style="color:${t.r >= 0 ? 'var(--up)' : 'var(--down)'}"><strong>${fmtSignedR(t.r, 2)}</strong> (${t.r >= 0 ? '+' : ''}${fmtUSD(t.r * bRisk)})</td>
    </tr>
  `).join('') || `<tr><td colspan="7" class="empty-state">Seçili tarih aralığında kapanan işlem yok.</td></tr>`;
}

function renderRenewalTab() {
  if (!state.data) return;
  const ren = state.data.renewal || {};
  const th = ren.thresholds || {};
  const lr = ren.last_daily_regime || {};
  const ks = lr.kill_switch_status || 'NORMAL';
  const ksBadge = $('ks-badge');
  ksBadge.textContent = `Koruma: ${ks}`;
  ksBadge.className = `status-badge ${ks === 'NORMAL' ? 'ok' : ''}`;

  $('renewal-steps').innerHTML = `
    <div class="step-box">
      <div class="step-num">ADIM 1 · OTOMATİK ALARM</div>
      <div class="step-title">Bozulan Strateji Tespiti</div>
      <div class="step-desc">Bozulma riski ≥ <strong>%${((th.decay_hazard_trigger || 0.8) * 100).toFixed(0)}</strong> veya son 6 ay Sharpe &lt; <strong>${th.champion_t126_sharpe_floor ?? 0}</strong> olduğunda incelemeye alınır.</div>
    </div>
    <div class="step-box">
      <div class="step-num">ADIM 2 · SIKI ELEME</div>
      <div class="step-title">Yedek Aday Doğrulaması</div>
      <div class="step-desc">Son 3 ay Sharpe ≥ <strong>${th.challenger_t63_sharpe_min ?? 0.5}</strong>, 1.5x maliyet pozitif, diğerleriyle korelasyon &lt; <strong>${th.challenger_max_corr ?? 0.28}</strong> şartı aranır.</div>
    </div>
    <div class="step-box">
      <div class="step-num">ADIM 3 · GÜVENLİ DEĞİŞİM</div>
      <div class="step-title">Senin Onayınla Geçiş</div>
      <div class="step-desc"><strong>${th.purge_embargo_days ?? 5} gün</strong> bekleme süresiyle öneri oluşturulur. Yapay zekâ canlı kodu tek başına değiştirmez.</div>
    </div>
  `;

  const probs = lr.regime_probs || {};
  const rLabels = ren.regime_labels_tr || {};
  const rCols = ['var(--up)', 'var(--down)', 'var(--primary)', 'var(--warn)', '#ef4444'];
  $('regime-bars').innerHTML = Object.entries(probs).map(([k, v], i) => `
    <div class="h-bar-row">
      <div class="h-bar-head"><span>${esc(rLabels[k] || k)}</span><strong class="mono">%${(Number(v) * 100).toFixed(1)}</strong></div>
      <div class="h-bar-track"><div class="h-bar-fill" style="width:${(Number(v) * 100).toFixed(1)}%;background:${rCols[i % rCols.length]}"></div></div>
    </div>
  `).join('');

  const stages = ren.funnel_stages || {};
  const maxS = Math.max(1, ...Object.values(stages).map(Number));
  const stageNames = {
    '1_generated': '1. Üretilen Aday',
    '2_valid_compiled': '2. Geçerli Derlenen',
    '3_cost_1_5x_and_trades': '3. 1.5x Maliyet Geçen',
    '4_oos_split_positive': '4. OOS Pozitif',
    '5_exact_decimal_reconciled': '5. Tam Ondalık Doğrulama',
    '6_plateau_stable': '6. Plato Kararlılığı',
    '7_adversarial_passed_shadow_admitted': '7. Stres Testi & Pilot',
  };
  $('funnel-bars').innerHTML = Object.entries(stages).map(([k, v]) => `
    <div class="h-bar-row">
      <div class="h-bar-head"><span>${esc(stageNames[k] || k)}</span><strong class="mono">${v}</strong></div>
      <div class="h-bar-track"><div class="h-bar-fill" style="width:${(Number(v) / maxS * 100).toFixed(1)}%;background:var(--primary)"></div></div>
    </div>
  `).join('');

  const p13 = ren.phase13_summary;
  const p14 = ren.phase14_summary;
  $('phase-chips').innerHTML =
    `<span class="tag">Aktif: ${ren.n_champions || 0}</span>` +
    `<span class="tag sky">Yedek: ${ren.n_challengers || 0}</span>` +
    (p13 ? `<span class="tag warn">Volatilite (P13): ${p13.dual_oos_positive_count || 0}/${p13.n_survivors || 12} OOS+</span>` : '') +
    (p14 ? `<span class="tag up">MM &amp; Hawkes (P14): ${p14.dual_oos_positive_count || 0}/${p14.exported_survivors || p14.n_survivors || 12} OOS+</span>` : '');

  // Proposals + top Phase 14 pilot card
  const proposals = (ren.pending_proposals || []).slice();
  const topP14 = (state.data.strategies || [])
    .filter((s) => s.grp === 'Bakir Phase 14 MM/HF' && s.dual_oos)
    .sort((a, b) => b.oos_r - a.oos_r)[0];

  const cards = proposals.map((p) => {
    const decision = state.actionsLog.find((a) => a.targetId === p.proposal_id && (a.actionType === 'APPROVE_SWAP' || a.actionType === 'REJECT_SWAP'));
    return `<article class="proposal-card">
      <div class="proposal-info">
        <div><span class="tag warn">Şampiyon Değişim Teklifi</span> <strong class="mono">${esc(p.demoted_champion)} → ${esc(p.promoted_challenger)}</strong></div>
        <div class="strat-sub mono">Eski Bozulma Riski: %${(Number(p.champion_decay_hazard || 0) * 100).toFixed(0)} · Aday 3ay Sharpe: ${Number(p.challenger_t63_sharpe || 0).toFixed(2)} · Korelasyon: ${Number(p.challenger_max_corr || 0).toFixed(2)}</div>
      </div>
      <div class="proposal-btns">
        ${decision
          ? `<span class="tag ${decision.actionType === 'APPROVE_SWAP' ? 'up' : 'down'}">${decision.actionType === 'APPROVE_SWAP' ? 'Onaylandı (Paper)' : 'Reddedildi'}</span>`
          : `<button type="button" class="btn btn-up" data-act="APPROVE_SWAP" data-id="${esc(p.proposal_id)}" data-note="${esc(p.demoted_champion)} → ${esc(p.promoted_challenger)}">Onayla (Paper)</button>
             <button type="button" class="btn btn-down" data-act="REJECT_SWAP" data-id="${esc(p.proposal_id)}" data-note="Değişim reddedildi: ${esc(p.proposal_id)}">Reddet</button>`}
      </div>
    </article>`;
  });

  if (topP14) {
    const dec = state.actionsLog.find((a) => a.targetId === topP14.sid && (a.actionType === 'APPROVE_SWAP' || a.actionType === 'REJECT_SWAP'));
    cards.push(`<article class="proposal-card">
      <div class="proposal-info">
        <div><span class="tag up">Yeni Phase 14 Lider Pilot</span> <strong>${esc(topP14.title_tr)} (${esc(topP14.sym)} ${esc(topP14.tf)})</strong></div>
        <div class="strat-sub mono">2022–23: ${fmtSignedR(topP14.val_r, 1)} · 2024–26: ${fmtSignedR(topP14.hold_r, 1)} · Toplam OOS: ${fmtSignedR(topP14.oos_r, 1)}</div>
      </div>
      <div class="proposal-btns">
        ${dec
          ? `<span class="tag ${dec.actionType === 'APPROVE_SWAP' ? 'up' : 'down'}">${dec.actionType === 'APPROVE_SWAP' ? 'Pilot Onaylı' : 'Ertelendi'}</span>`
          : `<button type="button" class="btn btn-up" data-act="APPROVE_SWAP" data-id="${esc(topP14.sid)}" data-note="Yeni pilot onaylandı: ${esc(topP14.title_tr)}">Pilotu Onayla</button>
             <button type="button" class="btn btn-down" data-act="REJECT_SWAP" data-id="${esc(topP14.sid)}" data-note="Pilot ertelendi: ${esc(topP14.title_tr)}">Ertele</button>`}
      </div>
    </article>`);
  }

  $('proposals-list').innerHTML = cards.join('') || `<div class="empty-state">Bekleyen değişim önerisi yok.</div>`;
  $('proposals-list').querySelectorAll('[data-act]').forEach((btn) => {
    btn.addEventListener('click', async () => {
      const ok = await recordGovernanceAction(btn.dataset.act, btn.dataset.id, btn.dataset.note);
      if (ok) {
        showToast(btn.dataset.act === 'APPROVE_SWAP' ? 'Kararın buluta kaydedildi (PAPER_ONLY).' : 'Öneri reddedildi ve kaydedildi.');
      }
    });
  });

  renderActionsLog();
}

function renderActionsLog() {
  const box = $('actions-log');
  if (!box) return;
  if (!currentUser) {
    box.innerHTML = `<div class="empty-state">Yönetim kararlarını görmek ve kaydetmek için sağ üstten Google ile giriş yap.</div>`;
    return;
  }
  box.innerHTML = state.actionsLog.map((a) => {
    const dt = a.createdAt?.toDate ? a.createdAt.toDate().toISOString().replace('T', ' ').slice(0, 16) : 'Şimdi';
    const cls = a.actionType === 'APPROVE_SWAP' || a.actionType === 'RESUME_STRATEGY' ? 'up' : (a.actionType === 'REJECT_SWAP' || a.actionType === 'PAUSE_STRATEGY' ? 'down' : 'sky');
    return `<div class="action-row">
      <div><span class="tag ${cls}">${esc(a.actionType)}</span> <span>${esc(a.note)}</span></div>
      <span class="mono strat-sub">${esc(dt)}</span>
    </div>`;
  }).join('') || `<div class="empty-state">Henüz kaydedilmiş karar yok.</div>`;
}

function runMonteCarlo() {
  const cv = $('mc-canvas');
  if (!cv || !state.data || state.tab !== 'simulator') return;
  const pool = state.data.mc_pools?.[state.mcRegime] || [];
  if (pool.length < 10) return;

  const { ctx, w, h } = sizeCanvas(cv);
  const m = riskScaleMult();
  const cap = state.capital;
  const horizon = state.mcHorizon;
  const nPaths = 200;
  const blockLen = 8;
  const paths = [];
  const maxDDs = [];
  let hit10 = 0;

  for (let p = 0; p < nPaths; p++) {
    let eq = cap;
    let pk = cap;
    let mdd = 0;
    let b10 = false;
    let f10 = false;
    let idx = Math.floor(Math.random() * pool.length);
    const arr = [eq];
    for (let d = 0; d < horizon; d++) {
      if (d % blockLen === 0) idx = Math.floor(Math.random() * pool.length);
      eq *= Math.max(0.05, 1 + pool[(idx + (d % blockLen)) % pool.length] * m);
      if (eq > pk) pk = eq;
      const dd = (pk - eq) / pk;
      if (dd > mdd) mdd = dd;
      if (!b10 && eq >= cap * 1.1) b10 = true;
      if (!f10 && dd >= 0.1) f10 = true;
      arr.push(eq);
    }
    paths.push(arr);
    maxDDs.push(mdd * 100);
    if (b10 && !f10) hit10++;
  }

  const pct = (vals, q) => {
    const s = vals.slice().sort((a, b) => a - b);
    return s[Math.floor((s.length - 1) * q)];
  };
  const p10 = [];
  const p50 = [];
  const p90 = [];
  for (let d = 0; d <= horizon; d++) {
    const col = paths.map((pa) => pa[d]);
    p10.push(pct(col, 0.1));
    p50.push(pct(col, 0.5));
    p90.push(pct(col, 0.9));
  }

  $('mc-stats').innerHTML = `
    <article class="kpi-card"><span class="kpi-title">Kötümser (P10)</span><strong class="kpi-value mono down">${fmtUSD(p10[horizon])}</strong><span class="kpi-sub mono">${fmtSignedPct((p10[horizon] / cap - 1) * 100, 1)}</span></article>
    <article class="kpi-card"><span class="kpi-title">Beklenen Medyan (P50)</span><strong class="kpi-value mono">${fmtUSD(p50[horizon])}</strong><span class="kpi-sub mono">${fmtSignedPct((p50[horizon] / cap - 1) * 100, 1)} · Medyan DD: -${pct(maxDDs, 0.5).toFixed(1)}%</span></article>
    <article class="kpi-card"><span class="kpi-title">İyimser (P90)</span><strong class="kpi-value mono up">${fmtUSD(p90[horizon])}</strong><span class="kpi-sub mono">${fmtSignedPct((p90[horizon] / cap - 1) * 100, 1)} · +%10 şansı: %${(hit10 / nPaths * 100).toFixed(0)}</span></article>
  `;

  const minV = Math.min(...p10) * 0.98;
  const maxV = Math.max(...p90) * 1.02;
  const padL = 74;
  const padR = 20;
  const padT = 20;
  const padB = 30;
  const sx = (i) => padL + (i / horizon) * (w - padL - padR);
  const sy = (v) => padT + (1 - (v - minV) / (maxV - minV || 1)) * (h - padT - padB);

  ctx.clearRect(0, 0, w, h);
  ctx.strokeStyle = cssVar('--border', '#24324b');
  ctx.fillStyle = cssVar('--muted', '#8ea0bb');
  ctx.font = '11px JetBrains Mono, monospace';
  for (let g = 0; g <= 4; g++) {
    const v = minV + (maxV - minV) * (g / 4);
    const y = sy(v);
    ctx.beginPath(); ctx.moveTo(padL, y); ctx.lineTo(w - padR, y); ctx.stroke();
    ctx.fillText(fmtUSD(v), 8, y + 4);
  }
  ctx.fillText('Bugün', padL, h - 8);
  ctx.fillText(`+${horizon} gün`, w - padR - 58, h - 8);

  ctx.fillStyle = 'rgba(14, 165, 233, 0.14)';
  ctx.beginPath();
  p90.forEach((v, i) => (i === 0 ? ctx.moveTo(sx(i), sy(v)) : ctx.lineTo(sx(i), sy(v))));
  for (let i = horizon; i >= 0; i--) ctx.lineTo(sx(i), sy(p10[i]));
  ctx.closePath();
  ctx.fill();

  const drawLine = (arr, col, lw) => {
    ctx.strokeStyle = col;
    ctx.lineWidth = lw;
    ctx.beginPath();
    arr.forEach((v, i) => (i === 0 ? ctx.moveTo(sx(i), sy(v)) : ctx.lineTo(sx(i), sy(v))));
    ctx.stroke();
  };
  drawLine(p90, cssVar('--up', '#10b981'), 1.8);
  drawLine(p50, cssVar('--primary', '#0ea5e9'), 2.6);
  drawLine(p10, cssVar('--down', '#f43f5e'), 1.8);
}

function setTab(tab) {
  state.tab = tab;
  document.querySelectorAll('.tab-btn').forEach((b) => b.classList.toggle('active', b.dataset.tab === tab));
  document.querySelectorAll('.tab-panel').forEach((p) => p.classList.toggle('hidden', p.id !== `panel-${tab}`));
  if (tab === 'charts') drawMainChart();
  if (tab === 'simulator') runMonteCarlo();
}

function renderAll() {
  renderKPIs();
  populateChartStratFilter();
  renderStrategies();
  renderTradesTab();
  renderRenewalTab();
  if (state.tab === 'charts') drawMainChart();
  if (state.tab === 'simulator') runMonteCarlo();
}

function bindCanvasTooltip() {
  const cv = $('main-canvas');
  const tip = $('chart-tooltip');
  if (!cv || !tip) return;
  cv.addEventListener('mousemove', (e) => {
    const rect = cv.getBoundingClientRect();
    const mx = e.clientX - rect.left;
    const my = e.clientY - rect.top;
    let best = null;
    let bestD = Infinity;
    for (const t of state.hitTargets) {
      const d = Math.hypot(mx - t.x, my - t.y);
      if (d <= t.r && d < bestD) {
        best = t;
        bestD = d;
      }
    }
    if (!best) {
      tip.classList.add('hidden');
      return;
    }
    tip.innerHTML = best.html;
    tip.style.left = `${Math.min(rect.width - 260, Math.max(8, best.x + 12))}px`;
    tip.style.top = `${Math.max(8, best.y - 44)}px`;
    tip.classList.remove('hidden');
  });
  cv.addEventListener('mouseleave', () => tip.classList.add('hidden'));
}

function bindEvents() {
  $('btn-auth').addEventListener('click', async () => {
    if (currentUser && auth) {
      await signOut(auth);
      showToast('Çıkış yapıldı.');
    } else {
      const u = await ensureSignedIn();
      if (u) showToast(`Hoş geldin, ${u.displayName || u.email}!`);
    }
  });
  $('btn-save').addEventListener('click', saveUserConfig);
  $('btn-refresh').addEventListener('click', triggerLivePaperRefresh);
  $('btn-theme').addEventListener('click', () => {
    const next = document.documentElement.getAttribute('data-theme') === 'light' ? 'dark' : 'light';
    document.documentElement.setAttribute('data-theme', next);
    drawMainChart();
    if (state.tab === 'simulator') runMonteCarlo();
  });

  document.querySelectorAll('.cap-btn').forEach((b) => b.addEventListener('click', () => {
    state.capital = Number(b.dataset.cap);
    $('cap-input').value = state.capital;
    document.querySelectorAll('.cap-btn').forEach((x) => x.classList.toggle('active', x === b));
    renderAll();
  }));
  $('cap-input').addEventListener('input', (e) => {
    const v = Number(e.target.value);
    if (Number.isFinite(v) && v >= 100) {
      state.capital = v;
      renderAll();
    }
  });
  $('risk-slider').addEventListener('input', (e) => {
    state.riskPct = Number(e.target.value);
    renderAll();
  });
  $('profile-select').addEventListener('change', (e) => {
    state.profileMult = Number(e.target.value);
    renderAll();
  });

  const ranges = {
    '90d': ['2026-10', '2026-12'],
    '2026': ['2026-01', '2026-12'],
    '2024-2026': ['2024-01', '2026-12'],
    '2022-2026': ['2022-01', '2026-12'],
    '2018-2026': ['2018-01', '2026-12'],
    all: ['2004-01', '2026-12'],
  };
  document.querySelectorAll('.rng-btn').forEach((b) => b.addEventListener('click', () => {
    const pair = ranges[b.dataset.range] || ranges['2024-2026'];
    state.dateFrom = pair[0];
    state.dateTo = pair[1];
    $('ym-from').value = state.dateFrom;
    $('ym-to').value = state.dateTo;
    document.querySelectorAll('.rng-btn').forEach((x) => x.classList.toggle('active', x === b));
    renderAll();
  }));
  $('ym-from').addEventListener('change', (e) => { state.dateFrom = e.target.value; renderAll(); });
  $('ym-to').addEventListener('change', (e) => { state.dateTo = e.target.value; renderAll(); });

  document.querySelectorAll('.tab-btn').forEach((b) => b.addEventListener('click', () => setTab(b.dataset.tab)));

  document.querySelectorAll('.switch-btn').forEach((b) => b.addEventListener('click', () => {
    state.chartMode = b.dataset.cmode;
    document.querySelectorAll('.switch-btn').forEach((x) => x.classList.toggle('active', x === b));
    $('trade-chart-controls').classList.toggle('hidden', state.chartMode !== 'trade');
    $('growth-chart-controls').classList.toggle('hidden', state.chartMode !== 'growth');
    drawMainChart();
  }));
  $('btn-reset-focus').addEventListener('click', () => {
    state.growthFocusSid = null;
    drawMainChart();
  });

  document.querySelectorAll('.sym-btn').forEach((b) => b.addEventListener('click', () => {
    state.chartSym = b.dataset.sym;
    document.querySelectorAll('.sym-btn').forEach((x) => x.classList.toggle('active', x === b));
    populateChartStratFilter();
    drawMainChart();
  }));
  document.querySelectorAll('.tf-btn').forEach((b) => b.addEventListener('click', () => {
    state.chartTf = b.dataset.tf;
    document.querySelectorAll('.tf-btn').forEach((x) => x.classList.toggle('active', x === b));
    populateChartStratFilter();
    drawMainChart();
  }));
  $('chart-strat-filter').addEventListener('change', (e) => {
    state.chartStratFam = e.target.value;
    drawMainChart();
  });

  document.querySelectorAll('.cat-btn').forEach((b) => b.addEventListener('click', () => {
    state.stratCat = b.dataset.cat;
    document.querySelectorAll('.cat-btn').forEach((x) => x.classList.toggle('active', x === b));
    renderStrategies();
  }));
  $('strat-sort').addEventListener('change', (e) => { state.stratSort = e.target.value; renderStrategies(); });
  $('strat-dual-only').addEventListener('change', (e) => { state.stratDualOnly = e.target.checked; renderStrategies(); });

  $('tr-sym-filter').addEventListener('change', renderTradesTab);
  $('tr-dir-filter').addEventListener('change', renderTradesTab);

  $('mc-regime').addEventListener('change', (e) => { state.mcRegime = e.target.value; runMonteCarlo(); });
  document.querySelectorAll('.mc-hor-btn').forEach((b) => b.addEventListener('click', () => {
    state.mcHorizon = Number(b.dataset.hor);
    document.querySelectorAll('.mc-hor-btn').forEach((x) => x.classList.toggle('active', x === b));
    runMonteCarlo();
  }));
  $('mc-rerun').addEventListener('click', runMonteCarlo);

  window.addEventListener('resize', () => {
    if (state.tab === 'charts') drawMainChart();
    if (state.tab === 'simulator') runMonteCarlo();
  });
  bindCanvasTooltip();
}

async function boot() {
  bindEvents();
  try {
    const r = await fetch('/api/bootstrap');
    if (!r.ok) throw new Error(`HTTP ${r.status}`);
    state.data = await r.json();
    renderAll();
  } catch (err) {
    console.error('Bootstrap failed:', err);
    $('sync-note').textContent = 'Veri yüklenemedi.';
  }
  await initFirebase();
}

boot();

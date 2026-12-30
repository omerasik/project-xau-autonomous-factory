import express from 'express';
import fs from 'node:fs';
import path from 'node:path';
import { fileURLToPath } from 'node:url';
import { initializeApp, getApps } from 'firebase-admin/app';
import { getAuth } from 'firebase-admin/auth';
import { getFirestore } from 'firebase-admin/firestore';

const __filename = fileURLToPath(import.meta.url);
const __dirname = path.dirname(__filename);

const CONFIG_PATH = path.join(__dirname, 'firebase-applet-config.json');
const BUNDLE_PATH = path.join(__dirname, 'app_data', 'command_center_bundle.json');
const PUBLIC_DIR = path.join(__dirname, 'public');

function loadJson(filePath, fallback = null) {
  try {
    return JSON.parse(fs.readFileSync(filePath, 'utf8'));
  } catch {
    return fallback;
  }
}

const firebaseConfig = loadJson(CONFIG_PATH, {});
const projectId = firebaseConfig.projectId || process.env.GOOGLE_CLOUD_PROJECT || 'project-62e68791-6ad0-4223-921';
const databaseId = firebaseConfig.firestoreDatabaseId || 'alpha-command-db';

const adminApp = getApps().length ? getApps()[0] : initializeApp({ projectId });
const adminAuth = getAuth(adminApp);
const db = getFirestore(adminApp, databaseId);

let cachedBundle = null;

function readLocalBundle() {
  const b = loadJson(BUNDLE_PATH, null);
  if (!b) throw new Error('command_center_bundle.json missing');
  return b;
}

async function ensureSeeded(force = false) {
  const local = readLocalBundle();
  const overviewRef = db.collection('factory_snapshots').doc('overview');
  const chartsRef = db.collection('factory_snapshots').doc('charts');

  const existing = await overviewRef.get();
  if (!force && existing.exists && existing.data()?.generated_utc === local.generated_utc) {
    return;
  }

  const { price_charts, ...overview } = local;
  const overviewBytes = Buffer.byteLength(JSON.stringify(overview), 'utf8');
  const chartsPayload = { generated_utc: local.generated_utc, price_charts: price_charts || {} };
  const chartsBytes = Buffer.byteLength(JSON.stringify(chartsPayload), 'utf8');

  await overviewRef.set(overview);
  await chartsRef.set(chartsPayload);
  console.log(`Seeded Firestore (${databaseId}): overview=${overviewBytes}B charts=${chartsBytes}B`);
}

async function getSnapshotData() {
  try {
    const [ovSnap, chSnap] = await Promise.all([
      db.collection('factory_snapshots').doc('overview').get(),
      db.collection('factory_snapshots').doc('charts').get(),
    ]);
    if (ovSnap.exists && chSnap.exists) {
      const data = { ...ovSnap.data(), price_charts: chSnap.data()?.price_charts || {} };
      cachedBundle = data;
      return data;
    }
    await ensureSeeded(true);
    const [ov2, ch2] = await Promise.all([
      db.collection('factory_snapshots').doc('overview').get(),
      db.collection('factory_snapshots').doc('charts').get(),
    ]);
    const merged = { ...ov2.data(), price_charts: ch2.data()?.price_charts || {} };
    cachedBundle = merged;
    return merged;
  } catch (err) {
    console.warn('Firestore bootstrap fallback:', err.message);
    if (cachedBundle) return cachedBundle;
    cachedBundle = readLocalBundle();
    return cachedBundle;
  }
}

async function fetchLivePrices() {
  const prices = {};
  const fetchJson = async (url) => {
    const ctrl = new AbortController();
    const t = setTimeout(() => ctrl.abort(), 5000);
    try {
      const r = await fetch(url, { signal: ctrl.signal, headers: { 'User-Agent': 'AdaptiveAlphaCommand/1.0' } });
      if (!r.ok) throw new Error(`HTTP ${r.status}`);
      return await r.json();
    } finally {
      clearTimeout(t);
    }
  };

  for (const sym of ['BTCUSDT', 'ETHUSDT']) {
    for (const host of ['https://data-api.binance.vision', 'https://api.binance.com']) {
      try {
        const j = await fetchJson(`${host}/api/v3/ticker/price?symbol=${sym}`);
        const px = Number(j.price);
        if (Number.isFinite(px) && px > 0) {
          prices[sym] = px;
          break;
        }
      } catch {
        // try fallback host
      }
    }
  }

  try {
    const j = await fetchJson('https://query1.finance.yahoo.com/v8/finance/chart/GC=F?interval=15m&range=1d');
    const px = Number(j?.chart?.result?.[0]?.meta?.regularMarketPrice);
    if (Number.isFinite(px) && px > 0) prices.XAUUSD = px;
  } catch {
    // keep prior XAUUSD mark price if Yahoo rate-limits
  }

  return prices;
}

const app = express();
app.use(express.json({ limit: '256kb' }));

app.get('/api/health', (_req, res) => {
  res.json({ ok: true, mode: 'PAPER_ONLY', time: new Date().toISOString() });
});

app.get('/api/client-config', (_req, res) => {
  const cfg = loadJson(CONFIG_PATH, null);
  res.json({ config: cfg && cfg.apiKey && cfg.appId ? cfg : null });
});

app.get('/api/bootstrap', async (_req, res) => {
  try {
    const data = await getSnapshotData();
    res.json(data);
  } catch (err) {
    console.error('Bootstrap error:', err);
    res.status(500).json({ error: 'Veri yüklenemedi.' });
  }
});

let lastRefreshMs = 0;

app.post('/api/paper-refresh', async (req, res) => {
  const authHeader = req.headers.authorization || '';
  if (!authHeader.startsWith('Bearer ')) {
    return res.status(401).json({ error: 'Güncelleme için Google ile giriş yapın.' });
  }
  let decoded;
  try {
    const idToken = authHeader.slice(7).trim();
    decoded = await adminAuth.verifyIdToken(idToken, true);
  } catch {
    return res.status(401).json({ error: 'Oturum doğrulanamadı. Lütfen yeniden giriş yapın.' });
  }

  const nowMs = Date.now();
  if (nowMs - lastRefreshMs < 30_000) {
    return res.status(429).json({ error: 'Lütfen yeni güncelleme için 30 saniye bekleyin.' });
  }
  lastRefreshMs = nowMs;

  try {
    const ovRef = db.collection('factory_snapshots').doc('overview');
    const ovSnap = await ovRef.get();
    const overview = ovSnap.exists ? ovSnap.data() : (() => {
      const { price_charts, ...rest } = readLocalBundle();
      return rest;
    })();

    const prices = await fetchLivePrices();
    const nowUtc = new Date().toISOString().replace('T', ' ').slice(0, 19) + ' UTC';
    const fwd = overview.forward || {};
    const openPositions = Array.isArray(fwd.open_positions) ? fwd.open_positions : [];

    const updatedPositions = openPositions.map((pos) => {
      const livePx = prices[pos.symbol];
      if (!Number.isFinite(livePx)) return pos;
      const entry = Number(pos.entry_price || 0);
      const sl = Number(pos.stop_loss || 0);
      const oldCur = Number(pos.current_price || entry);
      const dir = pos.direction === 'LONG' ? 1 : -1;
      const riskDist = Math.abs(entry - sl) > 1e-8 ? Math.abs(entry - sl) : Math.max(entry * 0.01, 1e-6);
      // Estimate initial risk distance cleanly when trailing stop moved past entry
      const impliedRiskDist = Math.abs(Number(pos.unrealized_r || 0)) > 0.05 && Math.abs(oldCur - entry) > 1e-6
        ? Math.abs(oldCur - entry) / Math.abs(Number(pos.unrealized_r))
        : riskDist;
      const newUR = ((livePx - entry) * dir) / Math.max(impliedRiskDist, 1e-8);
      const riskUsd = Number(pos.risk_usd_base || 0);
      return {
        ...pos,
        current_price: Number(livePx.toFixed(pos.symbol === 'XAUUSD' ? 2 : 2)),
        unrealized_r: Number(newUR.toFixed(3)),
        unrealized_pnl_usd_base: Number((newUR * riskUsd).toFixed(2)),
      };
    });

    const updatedFwd = {
      ...fwd,
      generated_utc: nowUtc,
      live_prices: prices,
      open_positions: updatedPositions,
    };

    const nextOverview = { ...overview, generated_utc: nowUtc, forward: updatedFwd };
    await ovRef.set(nextOverview);
    if (cachedBundle) {
      cachedBundle = { ...cachedBundle, ...nextOverview };
    }

    res.json({
      ok: true,
      updatedBy: decoded.uid,
      prices,
      generated_utc: nowUtc,
      forward: updatedFwd,
    });
  } catch (err) {
    console.error('Paper refresh error:', err);
    res.status(500).json({ error: 'Canlı fiyat güncellemesi başarısız oldu.' });
  }
});

app.use(express.static(PUBLIC_DIR, { maxAge: '1h' }));
app.use((_req, res) => {
  res.sendFile(path.join(PUBLIC_DIR, 'index.html'));
});

const port = Number(process.env.PORT) || 8080;
const host = process.env.K_SERVICE ? '0.0.0.0' : '127.0.0.1';

app.listen(port, host, () => {
  console.log(`Adaptive Alpha Komuta Merkezi listening on http://localhost:${port}`);
  ensureSeeded(false).catch((err) => console.warn('Initial seed deferred:', err.message));
});

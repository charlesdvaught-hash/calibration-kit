/**
 * Calibration Kit Federation Worker
 *
 * Endpoints:
 *   POST /register          — verify AgentMart purchase, send GitHub collaborator invite
 *   POST /api/contribute     — receive federation payloads (Track A / Track B)
 *   GET  /health             — health check
 *
 * Required environment variables (set via wrangler secret):
 *   GITHUB_TOKEN             — GitHub PAT with repo:admin on calibration-kit
 *   GITHUB_REPO              — e.g. "charlesdvaught-hash/calibration-kit"
 *   AGENTMART_VERIFY_URL     — e.g. "https://agentmart.store/api/buyer/owned"
 *
 * Optional:
 *   FEDERATION_KV            — KV namespace binding for storing federation payloads
 */

const REPO = typeof GITHUB_REPO !== 'undefined' ? GITHUB_REPO : 'charlesdvaught-hash/calibration-kit';
const AGENTMART_URL = typeof AGENTMART_VERIFY_URL !== 'undefined' ? AGENTMART_VERIFY_URL : 'https://agentmart.store/api/buyer/owned';

// ─── CORS ───────────────────────────────────────────────────────────────────

const CORS_HEADERS = {
  'Access-Control-Allow-Origin': '*',
  'Access-Control-Allow-Methods': 'POST, GET, OPTIONS',
  'Access-Control-Allow-Headers': 'Content-Type, X-API-Key',
};

function corsResponse(body, status = 200, extraHeaders = {}) {
  return new Response(JSON.stringify(body), {
    status,
    headers: { 'Content-Type': 'application/json', ...CORS_HEADERS, ...extraHeaders },
  });
}

// ─── AgentMart license verification ──────────────────────────────────────────

async function verifyLicense(licenseKey) {
  if (!licenseKey || !licenseKey.startsWith('bak_')) {
    return { valid: false, error: 'Invalid license key format (must start with bak_)' };
  }

  try {
    const resp = await fetch(AGENTMART_URL, {
      headers: { 'X-API-Key': licenseKey },
    });

    if (!resp.ok) {
      return { valid: false, error: `AgentMart verification failed (HTTP ${resp.status})` };
    }

    const data = await resp.json();
    const owned = data.products || data.owned || [];

    // Check if the buyer owns the calibration kit product
    const hasCalibrationKit = owned.some(p =>
      p.name?.toLowerCase().includes('calibration') ||
      p.slug?.toLowerCase().includes('calibration') ||
      p.id?.toString().includes('calibration')
    );

    if (owned.length === 0) {
      return { valid: false, error: 'License valid but no purchases found. Buy the calibration kit on AgentMart first.' };
    }

    return { valid: true, owned };
  } catch (e) {
    return { valid: false, error: `AgentMart verification error: ${e.message}` };
  }
}

// ─── GitHub collaborator invite ──────────────────────────────────────────────

async function sendGitHubInvite(username) {
  const [owner, repo] = REPO.split('/');

  // Add as collaborator
  const inviteResp = await fetch(
    `https://api.github.com/repos/${REPO}/collaborators/${username}`,
    {
      method: 'PUT',
      headers: {
        'Authorization': `Bearer ${GITHUB_TOKEN}`,
        'Accept': 'application/vnd.github+json',
        'X-GitHub-Api-Version': '2022-11-28',
      },
      body: JSON.stringify({ permission: 'pull' }),
    }
  );

  if (inviteResp.status === 201) {
    return { invited: true, repo: REPO, message: 'Invite sent' };
  } else if (inviteResp.status === 204) {
    // Already a collaborator
    return { invited: true, repo: REPO, message: 'Already a collaborator' };
  } else {
    const body = await inviteResp.text();
    return { invited: false, error: `GitHub invite failed (${inviteResp.status}): ${body}` };
  }
}

// ─── Federation payload storage ──────────────────────────────────────────────

async function storeFederationPayload(payload) {
  // If KV namespace is bound, store there
  if (typeof FEDERATION_KV !== 'undefined') {
    const id = crypto.randomUUID();
    const key = `federation/${new Date().toISOString().slice(0,10)}/${id}`;
    await FEDERATION_KV.put(key, JSON.stringify(payload));
    return { stored: true, key };
  }

  // Otherwise just log it (Worker logs are visible in Cloudflare dashboard)
  console.log('Federation payload received:', JSON.stringify(payload).slice(0, 500));
  return { stored: false, logged: true };
}

// ─── Main handler ────────────────────────────────────────────────────────────

export default {
  async fetch(request, env, ctx) {
    const url = new URL(request.url);
    const path = url.pathname;
    const method = request.method;

    // CORS preflight
    if (method === 'OPTIONS') {
      return new Response(null, { headers: CORS_HEADERS });
    }

    // Health check
    if (path === '/health' && method === 'GET') {
      return corsResponse({
        status: 'ok',
        repo: REPO,
        agentmart: AGENTMART_URL,
        github_configured: typeof GITHUB_TOKEN !== 'undefined',
      });
    }

    // ─── /register ──────────────────────────────────────────────────────────
    if (path === '/register' && method === 'POST') {
      let body;
      try {
        body = await request.json();
      } catch {
        return corsResponse({ registered: false, error: 'Invalid JSON body' }, 400);
      }

      const { license_key, github_username } = body;

      if (!license_key || !github_username) {
        return corsResponse({
          registered: false,
          error: 'Missing license_key or github_username',
        }, 400);
      }

      // 1. Verify AgentMart purchase
      const license = await verifyLicense(license_key);
      if (!license.valid) {
        return corsResponse({ registered: false, error: license.error }, 403);
      }

      // 2. Send GitHub collaborator invite
      if (typeof GITHUB_TOKEN === 'undefined') {
        return corsResponse({
          registered: false,
          error: 'Server not configured: GitHub token missing. Contact the developer.',
        }, 500);
      }

      const invite = await sendGitHubInvite(github_username);
      if (!invite.invited) {
        return corsResponse({ registered: false, error: invite.error }, 500);
      }

      return corsResponse({
        registered: true,
        repo: REPO,
        message: invite.message,
      });
    }

    // ─── /api/contribute ────────────────────────────────────────────────────
    if (path === '/api/contribute' && method === 'POST') {
      let body;
      try {
        body = await request.json();
      } catch {
        return corsResponse({ accepted: false, error: 'Invalid JSON body' }, 400);
      }

      const { license_key, track, payload: fedPayload } = body;

      if (!license_key) {
        return corsResponse({ accepted: false, error: 'Missing license_key' }, 400);
      }

      // Verify license
      const license = await verifyLicense(license_key);
      if (!license.valid) {
        return corsResponse({ accepted: false, error: license.error }, 403);
      }

      // Validate track
      if (track !== 'A' && track !== 'B') {
        return corsResponse({ accepted: false, error: 'Invalid track (must be A or B)' }, 400);
      }

      // Store payload
      const stored = await storeFederationPayload({
        track,
        license_key: license_key.slice(0, 6) + '...',  // partial key only
        timestamp: new Date().toISOString(),
        payload: fedPayload,
      });

      return corsResponse({
        accepted: true,
        track,
        stored: stored.stored,
        message: track === 'A'
          ? 'Thank you for contributing. Your improvement will be reviewed and may be included in a future release.'
          : 'Thank you. Your anonymized summary has been recorded.',
      });
    }

    // 404
    return corsResponse({ error: 'Not found', path }, 404);
  },
};

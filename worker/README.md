# Calibration Kit Federation Worker

Cloudflare Worker that handles:
- **`/register`** — verifies AgentMart purchase, sends GitHub collaborator invite to the private source repo
- **`/api/contribute`** — receives federation payloads (Track A code diffs, Track B anonymized summaries)
- **`/health`** — health check

## Deploy

```bash
cd worker
npm install
npx wrangler login

# Set secrets
npx wrangler secret put GITHUB_TOKEN    # GitHub PAT with repo:admin on calibration-kit
npx wrangler secret put AGENTMART_VERIFY_URL  # e.g. https://agentmart.store/api/buyer/owned

# Deploy
npm run deploy
```

The deploy output gives you the Worker URL (e.g. `https://calibration-kit-federation.<your-subdomain>.workers.dev`).

## After deploy

Update the placeholder URLs in `register.py` and `federation.py` (in the private repo) to point to your deployed Worker:

```bash
# In register.py:
#   WEBHOOK_URL = os.environ.get("CALIBRATION_KIT_WEBHOOK_URL",
#       "https://calibration-kit-federation.<your-subdomain>.workers.dev")

# In federation.py:
#   WEBHOOK_URL = os.environ.get("CALIBRATION_KIT_WEBHOOK_URL",
#       "https://calibration-kit-federation.<your-subdomain>.workers.dev/api/contribute")
```

Or just set the `CALIBRATION_KIT_WEBHOOK_URL` env var on the buyer's machine.

## Optional: KV storage for federation payloads

To persist federation payloads (instead of just logging them):

```bash
npx wrangler kv namespace create FEDERATION_KV
# Copy the ID into wrangler.toml [[kv_namespaces]] section
npm run deploy
```

## Testing

```bash
# Health check
curl https://calibration-kit-federation.<your-subdomain>.workers.dev/health

# Register (dry run — will fail without valid AgentMart key)
curl -X POST https://calibration-kit-federation.<your-subdomain>.workers.dev/register \
  -H "Content-Type: application/json" \
  -d '{"license_key":"bak_test","github_username":"testuser"}'
```

## Environment variables

| Variable | Where | Required | Description |
|---|---|---|---|
| `GITHUB_TOKEN` | wrangler secret | Yes | GitHub PAT with `repo:admin` on the private calibration-kit repo |
| `AGENTMART_VERIFY_URL` | wrangler secret | Yes | AgentMart buyer verification endpoint |
| `GITHUB_REPO` | wrangler.toml var | Yes | Full repo name: `owner/calibration-kit` |
| `FEDERATION_KV` | wrangler.toml binding | No | KV namespace for persisting federation payloads |

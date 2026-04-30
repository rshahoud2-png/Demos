# Deployment Options for Lifestyle Entertainment Storefront

Current repo path: `/workspace/Demos`

## Is it ready?

Yes — **ready for deployment** as a FastAPI app with merch preview + React-friendly APIs:

- Preview UI: `GET /store-preview`
- Shopify guide: `GET /shopify/setup-guide`
- React APIs: `GET /api/lifestyle/brand`, `GET /api/lifestyle/products`
- Status: `GET /store/status`

## Where you can deploy

## 1) Fly.io (recommended for this repo)

Why: this project already includes Docker/Fly-friendly structure.

### Steps

1. Install Fly CLI.
2. Login: `fly auth login`
3. Initialize app: `fly launch --name lifestyle-entertainment-store`
4. Set secrets:
   - `fly secrets set OPENAI_API_KEY=...`
   - `fly secrets set TWILIO_ACCOUNT_SID=...`
   - `fly secrets set TWILIO_AUTH_TOKEN=...`
5. Deploy: `fly deploy`
6. Your live URL will be: `https://<app-name>.fly.dev/store-preview`

## 2) Render (easy UI deploy)

1. Push repo to GitHub.
2. Create a new **Web Service** on Render.
3. Build command: `pip install -r requirements.txt`
4. Start command: `python main.py`
5. Add env vars from `.env` keys.
6. Use generated Render URL + `/store-preview`.

## 3) Railway

1. Connect GitHub repo to Railway.
2. Set environment variables.
3. Deploy from Dockerfile or Python runtime.
4. Open `<railway-url>/store-preview`.

## Repo snapshot

- Branch: `work`
- Local path: `/workspace/Demos`

If you want, I can also add a one-click deploy button (Fly/Render) in README.

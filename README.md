# Abe's Barbershop AI Receptionist Demo

A Voice + SMS AI receptionist demo for Abe's Barbershop (Whitehall, PA) using Python FastAPI, Twilio, and OpenAI.

## Features

- **Voice Calls**: Twilio voice integration with speech recognition
- **SMS**: Automated SMS responses via Twilio
- **AI-Powered**: OpenAI GPT-4o-mini for natural conversations
- **Appointment Logging**: Captures appointment requests to file
- **Conversation Logging**: Full JSONL logging of all interactions

## Project Structure

```
abes-voice-receptionist-demo/
├── main.py              # FastAPI application with all routes
├── requirements.txt     # Python dependencies
├── .env.example         # Environment variables template
├── .gitignore          # Git ignore rules
├── README.md           # This file
├── Dockerfile          # Docker container config
├── fly.toml            # Fly.io deployment config (generated)
└── logs/               # Log files directory
    ├── conversations.jsonl  # All conversation logs
    └── appointments.txt     # Appointment requests
```

## Prerequisites

- Python 3.10+
- Twilio account with a phone number
- OpenAI API key
- ngrok (for local development)

## Local Development Setup (Windows 11)

### 1. Clone and Setup Environment

```powershell
# Navigate to project directory
cd C:\Users\raghe\abes-voice-receptionist-demo

# Create virtual environment
python -m venv venv

# Activate virtual environment
.\venv\Scripts\Activate.ps1

# Install dependencies
pip install -r requirements.txt
```

### 2. Configure Environment Variables

```powershell
# Copy example env file
copy .env.example .env

# Edit .env with your credentials (use notepad, VS Code, etc.)
notepad .env
```

Fill in your credentials:
- `OPENAI_API_KEY`: Get from https://platform.openai.com/api-keys
- `TWILIO_ACCOUNT_SID`: Get from https://console.twilio.com/
- `TWILIO_AUTH_TOKEN`: Get from https://console.twilio.com/
- `PUBLIC_BASE_URL`: Your ngrok URL (set after starting ngrok)

### 3. Start the Server

```powershell
# Run the FastAPI server
python main.py
```

Server will start at `http://localhost:8080`

### 4. Expose with ngrok

In a new terminal:

```powershell
# Install ngrok if not installed: https://ngrok.com/download
# Or via chocolatey: choco install ngrok

# Start ngrok tunnel
ngrok http 8080
```

Copy the HTTPS URL (e.g., `https://abc123.ngrok.io`) and update your `.env`:

```
PUBLIC_BASE_URL=https://abc123.ngrok.io
```

### 5. Configure Twilio Webhooks

1. Go to [Twilio Console](https://console.twilio.com/)
2. Navigate to **Phone Numbers** > **Manage** > **Active Numbers**
3. Click on your phone number
4. Configure webhooks:

**Voice & Fax Section:**
- "A Call Comes In": Webhook
- URL: `https://your-ngrok-url.ngrok.io/voice`
- HTTP Method: POST

**Messaging Section:**
- "A Message Comes In": Webhook
- URL: `https://your-ngrok-url.ngrok.io/sms`
- HTTP Method: POST

5. Click **Save**

### 6. Test the System

**Test Voice:**
Call your Twilio phone number and have a conversation!

**Test SMS:**
Send a text message to your Twilio phone number.

**Check Logs:**
```powershell
# View conversation logs
type logs\conversations.jsonl

# View appointment requests
type logs\appointments.txt
```

## API Endpoints

| Endpoint | Method | Description |
|----------|--------|-------------|
| `/` | GET | Health check and service info |
| `/health` | GET | Health check endpoint (returns `{"status":"ok"}`) |
| `/voice` | POST | Initial voice call handler (Twilio webhook) |
| `/voice/handle` | POST | Voice conversation handler (speech input) |
| `/sms` | POST | SMS message handler (Twilio webhook) |

## Fly.io Deployment

### 1. Install Fly CLI

```powershell
# Install via PowerShell
pwsh -Command "iwr https://fly.io/install.ps1 -useb | iex"

# Or download from https://fly.io/docs/hands-on/install-flyctl/
```

### 2. Login to Fly.io

```powershell
fly auth login
```

### 3. Launch on Fly.io

The project includes a production-ready `Dockerfile`. Launch the app:

```powershell
# Initialize Fly app (first time only)
fly launch --name abes-barbershop-receptionist
```

### 4. Set Secrets via Fly CLI

**IMPORTANT**: Set all required secrets using `fly secrets set`. Never hardcode secrets in code or config files.

```powershell
# Set OpenAI API key (required)
fly secrets set OPENAI_API_KEY=sk-your-openai-api-key

# Set Twilio credentials (required)
fly secrets set TWILIO_ACCOUNT_SID=ACxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxx
fly secrets set TWILIO_AUTH_TOKEN=your-twilio-auth-token

# Set public URL for callbacks (optional, defaults to app URL)
fly secrets set PUBLIC_BASE_URL=https://abes-barbershop-receptionist.fly.dev
```

To view currently set secrets:
```powershell
fly secrets list
```

### 5. Deploy

```powershell
fly deploy
```

### 6. Update Twilio Webhooks for Production

Update your Twilio webhooks to point to:
- Voice: `https://abes-barbershop-receptionist.fly.dev/voice`
- SMS: `https://abes-barbershop-receptionist.fly.dev/sms`

### 7. View Logs and Status

```powershell
# Stream live logs
fly logs

# Check app status
fly status

# Open app in browser
fly open
```

## Business Information

The AI receptionist knows about:

- **Business**: Abe's Barbershop
- **Address**: 927 3rd St, Whitehall, PA 18052
- **Phone**: (610) 533-2246
- **Hours**:
  - Monday: Closed
  - Tuesday: 10:00 AM - 6:00 PM
  - Wednesday: 10:00 AM - 6:00 PM
  - Thursday: 10:00 AM - 7:00 PM
  - Friday: 9:00 AM - 6:00 PM
  - Saturday: 9:00 AM - 3:00 PM
  - Sunday: Closed
- **Services**: Men's Haircut, Beard Trimming, Men's Shaving (hot towel), Head Shave
- **Booking**: Square (not integrated in demo - appointment requests are logged)

## Strict Rules

The AI follows these rules:
1. Never invents prices, policies, or information not in the business data
2. For pricing questions, offers to take info for a callback
3. For appointments, collects: name, service, preferred day/time, phone
4. Conversations end after goodbye or 6 turns (voice)

## Logging

All interactions are logged to:

- `logs/conversations.jsonl` - JSON Lines format with:
  - timestamp
  - channel (voice/sms)
  - from (phone number)
  - transcript/body
  - ai_reply
  - call_sid/message_sid

- `logs/appointments.txt` - Human-readable appointment requests

## Troubleshooting

### ngrok not working
- Make sure ngrok is running and the URL is updated in `.env`
- Check that the URL matches in Twilio webhook settings

### No voice response
- Check that OPENAI_API_KEY is valid
- Verify Twilio webhook URL is correct (with /voice path)
- Check server logs for errors

### SMS not working
- Verify SMS webhook URL in Twilio (with /sms path)
- Check that your Twilio number has SMS capability

### "Technical difficulties" response
- Usually means OPENAI_API_KEY is missing or invalid
- Check your `.env` file and restart the server

## License

Demo project for educational purposes.


## Lifestyle Entertainment Merch Store Preview

This repo now includes a Shopify-ready merch concept for **Lifestyle Entertainment** with the slogan **"It's a Lifestyle"**.

### Included

- `templates/lifestyle_store_preview.html` — storefront visual concept.
- `shopify/lifestyle_merch_products.csv` — starter products import file for Shopify.
- `shopify/setup-guide.md` — launch checklist and theme customization instructions.

### Preview Endpoints

- `GET /store-preview` — renders the merch storefront concept page
- `GET /shopify/setup-guide` — returns setup instructions

- `GET /api/lifestyle/brand` — JSON brand/theme data for a React frontend
- `GET /api/lifestyle/products` — JSON merch catalog data for a React frontend
- `GET /store/status` — deployment status + local URLs
- `shopify/react-integration.md` — copy/paste React component example


## Deployment

See `DEPLOYMENT.md` for where to host this and exact deployment steps (Fly.io, Render, Railway).

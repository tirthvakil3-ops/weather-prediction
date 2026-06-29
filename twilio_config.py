import os

# Twilio Sandbox Credentials
# For a B.Tech project demo, use the Twilio Free Sandbox for WhatsApp
# Sign up at https://www.twilio.com/console and activate the WhatsApp Sandbox

TWILIO_ACCOUNT_SID = os.environ.get("TWILIO_ACCOUNT_SID", "YOUR_ACCOUNT_SID_STARTING_WITH_AC")
TWILIO_AUTH_TOKEN = os.environ.get("TWILIO_AUTH_TOKEN", "9BMKPE1XZDMULBBWZS7N2L5W")

# The sandbox number provided by Twilio (e.g., 'whatsapp:+14155238886')
TWILIO_WHATSAPP_SENDER = os.environ.get("TWILIO_WHATSAPP_SENDER", "whatsapp:+14155238886")

# Your verified mobile number (e.g., 'whatsapp:+919876543210')
TARGET_MOBILE_NUMBER = os.environ.get("TARGET_MOBILE_NUMBER", "whatsapp:+918866418300")

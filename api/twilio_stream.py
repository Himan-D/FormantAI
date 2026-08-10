import os
import json
import base64
import audioop
import wave
from fastapi import FastAPI, WebSocket, Request
from fastapi.responses import HTMLResponse
from src.engine import ProductionOrchestrator

app = FastAPI()

# Initialize our AI Engine globally so it stays in memory for all calls
print("[Booting] Loading AI Engine into Memory...")
orchestrator = ProductionOrchestrator()
print("[Booting] AI Engine Ready. Awaiting Calls.")

@app.post("/twiml")
async def twiml_response(request: Request):
    """
    Twilio hits this webhook when someone dials your phone number.
    We return XML (TwiML) telling Twilio to connect the call to our WebSocket!
    """
    host = request.headers.get("host")
    xml = f"""<?xml version="1.0" encoding="UTF-8"?>
<Response>
    <Say>This call is protected by Formant AI Deepfake and Aggression Detection.</Say>
    <Connect>
        <Stream url="wss://{host}/stream" />
    </Connect>
    <Pause length="40"/>
</Response>"""
    return HTMLResponse(content=xml, media_type="application/xml")

@app.websocket("/stream")
async def websocket_endpoint(websocket: WebSocket):
    """
    This is the "Plumbing Moat". Twilio streams raw live audio packets here.
    """
    await websocket.accept()
    print("[Call Connected] Receiving Live Audio Stream...")

    # We buffer 3 seconds of audio before sending to AI
    audio_buffer = bytearray()
    chunk_counter = 0

    try:
        while True:
            message = await websocket.receive_text()
            data = json.loads(message)
            
            if data['event'] == 'media':
                # Twilio sends base64 encoded PCMU (mulaw) audio
                payload = data['media']['payload']
                pcm_data = audioop.ulaw2lin(base64.b64decode(payload), 2)
                audio_buffer.extend(pcm_data)
                
                # Twilio sends 20ms chunks. 150 chunks = 3 seconds of audio
                chunk_counter += 1
                if chunk_counter >= 150:
                    print("\n[AI Trigger] Analyzing 3-second live audio buffer...")
                    
                    # 1. Save buffer to temporary wav file for the AI
                    temp_filename = f"live_buffer_{data['streamSid']}.wav"
                    with wave.open(temp_filename, 'wb') as wav_file:
                        wav_file.setnchannels(1)
                        wav_file.setsampwidth(2)
                        wav_file.setframerate(8000)
                        wav_file.writeframes(audio_buffer)
                    
                    # 2. Run the AI Orchestrator on the live clip!
                    result = orchestrator.analyze_audio(temp_filename)
                    
                    # 3. Enterprise Business Logic
                    if result['risk_assessment']['overall_risk_level'] in ["HIGH", "CRITICAL"]:
                        print(f"!!! FRAUD/ABUSE DETECTED !!! {result['risk_assessment']['active_flags']}")
                        print("--> Sending API signal to terminate call and alert Fraud Team.")
                        # In production: requests.post("bank.com/api/flag_call", json=result)
                    else:
                        print("--> Caller Verified. Audio is safe.")
                        
                    # Reset buffer for the next 3 seconds
                    audio_buffer.clear()
                    chunk_counter = 0
                    
    except Exception as e:
        print(f"[Call Disconnected] {e}")

if __name__ == "__main__":
    import uvicorn
    # Run server locally. In production you expose this via ngrok or AWS API Gateway.
    uvicorn.run(app, host="0.0.0.0", port=8000)

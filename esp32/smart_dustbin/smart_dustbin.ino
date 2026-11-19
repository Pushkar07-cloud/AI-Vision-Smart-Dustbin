/*
 * AI Smart Waste Segregation Dustbin - ESP32 Production Dual-Stack Firmware
 * Supports BOTH USB Serial AND Wi-Fi HTTP REST Control (Untethered Wireless Mode)
 * 
 * Hardware Wiring:
 *   Servo Signal  -> GPIO 13
 *   Servo Power   -> External LM2596 Output (+5V) -- NEVER ESP32 3.3V!
 *   Servo Ground  -> Common GND (ESP32 GND + LM2596 GND)
 * 
 *   HC-SR04 VCC   -> ESP32 VIN (5V)
 *   HC-SR04 Trig  -> GPIO 5
 *   HC-SR04 Echo  -> Voltage divider (1kΩ + 2kΩ) -> GPIO 18 (protects 3.3V GPIO)
 *   HC-SR04 GND   -> ESP32 GND
 */

#include <ESP32Servo.h>
#include <WiFi.h>
#include <WebServer.h>

// ============ WI-FI SETTINGS (FOR UNTETHERED WIRELESS MODE) ============
#define ENABLE_WIFI       true
const char* WIFI_SSID     = "YOUR_WIFI_SSID";       // Set your Wi-Fi name
const char* WIFI_PASS     = "YOUR_WIFI_PASSWORD";   // Set your Wi-Fi password
WebServer server(80);

// ============ PIN ASSIGNMENTS ============
#define SERVO_PIN         13
#define ULTRASONIC_TRIG   5
#define ULTRASONIC_ECHO   18    // Must use voltage divider!
#define LED_PIN           2

// ============ SERVO CALIBRATION POSITIONS ============
int servoPositions[6] = {
  20,    // 0: PLASTIC
  70,    // 1: ORGANIC
  120,   // 2: PAPER
  170,   // 3: METAL
  90,    // 4: HOME
  90     // 5: STOP
};

#define SERVO_MIN_US      500
#define SERVO_MAX_US      2400
#define OBJECT_DETECT_DIST 15.0
#define SERIAL_BAUD       115200

// ============ STATE VARIABLES ============
Servo myServo;
String inputString = "";
bool stringComplete = false;
bool emergencyStop = false;
int currentPosition = 90;

unsigned long lastUltrasonicRead = 0;
float lastDistance = 999.0;
bool objectDetected = false;
bool lastObjectState = false;

// ============ FUNCTION DECLARATIONS ============
void moveServo(int angle);
String executeCommand(String cmd);
void readUltrasonic();

// ============ WI-FI HTTP HANDLERS ============
void handleRoot() {
  String html = "<h1>VisionBin ESP32 Controller</h1>";
  html += "<p>Status: ONLINE</p>";
  html += "<p>Current Pos: " + String(currentPosition) + " deg</p>";
  html += "<p>Distance: " + String(lastDistance, 1) + " cm</p>";
  server.send(200, "text/html", html);
}

void handleStatus() {
  String json = "{";
  json += "\"status\":\"ONLINE\",";
  json += "\"pos\":" + String(currentPosition) + ",";
  json += "\"dist\":" + String(lastDistance, 1) + ",";
  json += "\"obj\":" + String(objectDetected ? "true" : "false") + ",";
  json += "\"estop\":" + String(emergencyStop ? "true" : "false");
  json += "}";
  server.send(200, "application/json", json);
}

void handleCommand() {
  if (!server.hasArg("cmd")) {
    server.send(400, "text/plain", "ERR:MISSING_CMD");
    return;
  }
  String cmd = server.arg("cmd");
  String result = executeCommand(cmd);
  server.send(200, "text/plain", result);
}

void setup() {
  Serial.begin(SERIAL_BAUD);
  inputString.reserve(64);

  pinMode(LED_PIN, OUTPUT);
  pinMode(ULTRASONIC_TRIG, OUTPUT);
  pinMode(ULTRASONIC_ECHO, INPUT);

  // Setup Servo
  myServo.setPeriodHertz(50);
  myServo.attach(SERVO_PIN, SERVO_MIN_US, SERVO_MAX_US);
  moveServo(servoPositions[4]); // HOME

  digitalWrite(LED_PIN, HIGH);

  // Initialize Wi-Fi if enabled
  if (ENABLE_WIFI) {
    Serial.println("\nConnecting to Wi-Fi: " + String(WIFI_SSID));
    WiFi.mode(WIFI_STA);
    WiFi.begin(WIFI_SSID, WIFI_PASS);
    
    int attempts = 0;
    while (WiFi.status() != WL_CONNECTED && attempts < 15) {
      delay(500);
      Serial.print(".");
      attempts++;
    }
    
    if (WiFi.status() == WL_CONNECTED) {
      Serial.println("\n✅ Wi-Fi Connected!");
      Serial.print("ESP32 IP Address: ");
      Serial.println(WiFi.localIP());
      
      server.on("/", handleRoot);
      server.on("/status", handleStatus);
      server.on("/command", handleCommand);
      server.begin();
      Serial.println("HTTP REST Server running on port 80");
    } else {
      Serial.println("\n⚠️ Wi-Fi connection timed out. Falling back to USB Serial only.");
    }
  }

  Serial.println("OK:STARTUP:SMART_DUSTBIN_READY");
  Serial.println("OK:STATUS:POS=" + String(currentPosition));
}

void loop() {
  // Handle HTTP REST Requests (Untethered Wi-Fi)
  if (ENABLE_WIFI && WiFi.status() == WL_CONNECTED) {
    server.handleClient();
  }

  // Handle USB Serial Requests (Tethered USB)
  while (Serial.available()) {
    char c = (char)Serial.read();
    if (c == '\n' || c == '\r') {
      if (inputString.length() > 0) {
        stringComplete = true;
      }
    } else {
      inputString += c;
    }
  }

  if (stringComplete) {
    String resp = executeCommand(inputString);
    Serial.println(resp);
    inputString = "";
    stringComplete = false;
  }

  // Ultrasonic distance polling
  if (millis() - lastUltrasonicRead >= 200) {
    readUltrasonic();
    lastUltrasonicRead = millis();
  }
}

// ============ COMMAND PROCESSOR ============
String executeCommand(String cmd) {
  cmd.trim();
  cmd.toUpperCase();
  if (cmd.length() == 0) return "";

  if (emergencyStop && cmd != "HOME" && cmd != "STATUS" && cmd != "STOP") {
    return "ERR:EMERGENCY_STOP";
  }

  if (cmd == "PLASTIC") {
    moveServo(servoPositions[0]);
    return "OK:PLASTIC:POS=" + String(servoPositions[0]);
  } else if (cmd == "ORGANIC") {
    moveServo(servoPositions[1]);
    return "OK:ORGANIC:POS=" + String(servoPositions[1]);
  } else if (cmd == "PAPER") {
    moveServo(servoPositions[2]);
    return "OK:PAPER:POS=" + String(servoPositions[2]);
  } else if (cmd == "METAL") {
    moveServo(servoPositions[3]);
    return "OK:METAL:POS=" + String(servoPositions[3]);
  } else if (cmd == "HOME") {
    emergencyStop = false;
    moveServo(servoPositions[4]);
    return "OK:HOME:POS=" + String(servoPositions[4]);
  } else if (cmd == "STOP") {
    emergencyStop = true;
    return "OK:STOP:EMERGENCY";
  } else if (cmd == "STATUS") {
    return "OK:STATUS:POS=" + String(currentPosition) +
           ":DIST=" + String(lastDistance, 1) +
           ":OBJ=" + (objectDetected ? "YES" : "NO");
  }

  return "ERR:INVALID_COMMAND:" + cmd;
}

void moveServo(int angle) {
  if (angle < 0) angle = 0;
  if (angle > 180) angle = 180;
  int step = (angle > currentPosition) ? 1 : -1;
  while (currentPosition != angle) {
    currentPosition += step;
    myServo.write(currentPosition);
    delay(5);
  }
  currentPosition = angle;
}

void readUltrasonic() {
  digitalWrite(ULTRASONIC_TRIG, LOW);
  delayMicroseconds(2);
  digitalWrite(ULTRASONIC_TRIG, HIGH);
  delayMicroseconds(10);
  digitalWrite(ULTRASONIC_TRIG, LOW);

  long duration = pulseIn(ULTRASONIC_ECHO, HIGH, 30000);
  if (duration == 0) {
    lastDistance = 999.0;
    objectDetected = false;
  } else {
    lastDistance = duration * 0.0343 / 2.0;
    objectDetected = (lastDistance <= OBJECT_DETECT_DIST);
  }
}

/*
 * AI Smart Waste Segregation Dustbin - ESP32 Firmware
 * 
 * Controls a servo motor based on serial commands from Python application.
 * Reads HC-SR04 ultrasonic sensor for object detection.
 * 
 * WIRING (configurable via constants below):
 *   Servo Signal -> GPIO 13 (configurable)
 *   Servo VCC   -> External 5V supply via LM2596 (NOT from ESP32 3.3V!)
 *   Servo GND   -> Common GND (ESP32 GND + LM2596 GND)
 *   
 *   HC-SR04 VCC  -> ESP32 5V (VIN pin)
 *   HC-SR04 Trig -> GPIO 5 (configurable)
 *   HC-SR04 Echo -> Voltage divider -> GPIO 18 (configurable)
 *   HC-SR04 GND  -> ESP32 GND
 *   
 * ⚠️ IMPORTANT: HC-SR04 Echo pin outputs 5V. ESP32 GPIO is 3.3V tolerant.
 *   Use a voltage divider (2 resistors) on the Echo pin:
 *     Echo -> 1kΩ -> GPIO 18
 *                 -> 2kΩ -> GND
 *   This converts 5V to ~3.3V safely.
 *   
 * ⚠️ IMPORTANT: Power servo from external supply (LM2596 output set to 5V-6V).
 *   Do NOT power servo from ESP32 3.3V or 5V pin (insufficient current).
 *   ALWAYS connect external supply GND to ESP32 GND (common ground).
 *   
 * Serial Commands (115200 baud):
 *   PLASTIC   -> Move servo to plastic position
 *   ORGANIC   -> Move servo to organic position  
 *   PAPER     -> Move servo to paper position
 *   METAL     -> Move servo to metal position
 *   HOME      -> Return servo to home/center position
 *   STOP      -> Emergency stop
 *   STATUS    -> Report current status
 *   CALIBRATE -> Enter calibration mode
 *   SETPOS:CATEGORY:ANGLE -> Set position for a category
 *   
 * Serial Responses:
 *   OK:COMMAND:POS=angle      -> Command executed successfully
 *   ERR:INVALID_COMMAND       -> Unknown command received
 *   ERR:EMERGENCY_STOP        -> Emergency stop is active
 *   DIST:XX.X                 -> Ultrasonic distance reading
 *   OBJECT:DETECTED           -> Object detected within range
 *   OBJECT:CLEARED            -> Object moved away
 */

#include <ESP32Servo.h>

// ============ CONFIGURABLE PIN ASSIGNMENTS ============
// Change these to match YOUR wiring
#define SERVO_PIN         13    // Servo signal wire
#define ULTRASONIC_TRIG   5     // HC-SR04 Trigger pin
#define ULTRASONIC_ECHO   18    // HC-SR04 Echo pin (through voltage divider!)
#define LED_PIN           2     // Built-in LED (status indicator)

// ============ SERVO CONFIGURATION ============
// Adjust these angles to match YOUR physical dustbin setup
// Use the CALIBRATE command to find the right angles
int servoPositions[6] = {
  20,    // PLASTIC  - position index 0
  70,    // ORGANIC  - position index 1
  120,   // PAPER    - position index 2
  170,   // METAL    - position index 3
  90,    // HOME     - position index 4
  90     // STOP     - position index 5 (stays at current)
};

// Servo pulse width range (adjust if servo doesn't reach full range)
#define SERVO_MIN_US      500   // Minimum pulse width in microseconds
#define SERVO_MAX_US      2400  // Maximum pulse width in microseconds

// ============ TIMING CONFIGURATION ============
#define SERVO_MOVE_DELAY    1000  // ms to wait after moving servo
#define SERVO_RETURN_DELAY  2000  // ms to wait before returning to HOME
#define ULTRASONIC_INTERVAL 200   // ms between ultrasonic readings
#define OBJECT_DETECT_DIST  15.0  // cm - object detection threshold
#define SERIAL_BAUD         115200

// ============ GLOBAL VARIABLES ============
Servo myServo;
String inputString = "";
bool stringComplete = false;
bool emergencyStop = false;
int currentPosition = 90;  // Current servo angle

// Ultrasonic
unsigned long lastUltrasonicRead = 0;
float lastDistance = 999.0;
bool objectDetected = false;
bool lastObjectState = false;

// Status LED
bool ledState = false;
unsigned long lastLedToggle = 0;


void setup() {
  Serial.begin(SERIAL_BAUD);
  
  // Reserve string buffer
  inputString.reserve(64);
  
  // Setup pins
  pinMode(LED_PIN, OUTPUT);
  pinMode(ULTRASONIC_TRIG, OUTPUT);
  pinMode(ULTRASONIC_ECHO, INPUT);
  
  // Attach servo
  myServo.setPeriodHertz(50);
  myServo.attach(SERVO_PIN, SERVO_MIN_US, SERVO_MAX_US);
  
  // Move to home position
  moveServo(servoPositions[4]);  // HOME
  
  // Status LED on
  digitalWrite(LED_PIN, HIGH);
  
  // Startup message
  delay(500);
  Serial.println("OK:STARTUP:SMART_DUSTBIN_READY");
  Serial.println("OK:STATUS:POS=" + String(currentPosition));
}


void loop() {
  // Read serial commands
  readSerial();
  
  // Process complete commands
  if (stringComplete) {
    processCommand(inputString);
    inputString = "";
    stringComplete = false;
  }
  
  // Read ultrasonic sensor periodically
  unsigned long now = millis();
  if (now - lastUltrasonicRead >= ULTRASONIC_INTERVAL) {
    readUltrasonic();
    lastUltrasonicRead = now;
  }
  
  // Blink LED if emergency stopped
  if (emergencyStop) {
    if (now - lastLedToggle >= 250) {
      ledState = !ledState;
      digitalWrite(LED_PIN, ledState);
      lastLedToggle = now;
    }
  }
}


// ============ SERIAL COMMUNICATION ============

void readSerial() {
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
}


void processCommand(String cmd) {
  cmd.trim();
  cmd.toUpperCase();
  
  if (cmd.length() == 0) return;
  
  // Emergency stop check (allow HOME and STATUS even during e-stop)
  if (emergencyStop && cmd != "HOME" && cmd != "STATUS" && cmd != "STOP") {
    Serial.println("ERR:EMERGENCY_STOP");
    return;
  }
  
  if (cmd == "PLASTIC") {
    moveServo(servoPositions[0]);
    Serial.println("OK:PLASTIC:POS=" + String(servoPositions[0]));
  }
  else if (cmd == "ORGANIC") {
    moveServo(servoPositions[1]);
    Serial.println("OK:ORGANIC:POS=" + String(servoPositions[1]));
  }
  else if (cmd == "PAPER") {
    moveServo(servoPositions[2]);
    Serial.println("OK:PAPER:POS=" + String(servoPositions[2]));
  }
  else if (cmd == "METAL") {
    moveServo(servoPositions[3]);
    Serial.println("OK:METAL:POS=" + String(servoPositions[3]));
  }
  else if (cmd == "HOME") {
    emergencyStop = false;
    moveServo(servoPositions[4]);
    digitalWrite(LED_PIN, HIGH);  // Solid LED
    Serial.println("OK:HOME:POS=" + String(servoPositions[4]));
  }
  else if (cmd == "STOP") {
    emergencyStop = true;
    Serial.println("OK:STOP:EMERGENCY");
  }
  else if (cmd == "STATUS") {
    String status = "OK:STATUS:POS=" + String(currentPosition);
    status += ":DIST=" + String(lastDistance, 1);
    status += ":OBJ=" + String(objectDetected ? "YES" : "NO");
    status += ":ESTOP=" + String(emergencyStop ? "YES" : "NO");
    Serial.println(status);
  }
  else if (cmd == "CALIBRATE") {
    Serial.println("OK:CALIBRATE:READY");
    Serial.println("INFO:Send SETPOS:CATEGORY:ANGLE to set positions");
    Serial.println("INFO:Categories: PLASTIC(0), ORGANIC(1), PAPER(2), METAL(3), HOME(4)");
    Serial.println("INFO:Example: SETPOS:0:25");
  }
  else if (cmd.startsWith("SETPOS:")) {
    handleSetPos(cmd);
  }
  else {
    Serial.println("ERR:INVALID_COMMAND:" + cmd);
  }
}


void handleSetPos(String cmd) {
  // Format: SETPOS:INDEX:ANGLE
  int firstColon = cmd.indexOf(':', 7);
  if (firstColon < 0) {
    Serial.println("ERR:SETPOS:BAD_FORMAT");
    return;
  }
  
  int index = cmd.substring(7, firstColon).toInt();
  int angle = cmd.substring(firstColon + 1).toInt();
  
  if (index < 0 || index > 4) {
    Serial.println("ERR:SETPOS:INVALID_INDEX:" + String(index));
    return;
  }
  
  if (angle < 0 || angle > 180) {
    Serial.println("ERR:SETPOS:INVALID_ANGLE:" + String(angle));
    return;
  }
  
  servoPositions[index] = angle;
  moveServo(angle);  // Move to the new position to verify
  
  String categories[] = {"PLASTIC", "ORGANIC", "PAPER", "METAL", "HOME"};
  Serial.println("OK:SETPOS:" + categories[index] + "=" + String(angle));
}


// ============ SERVO CONTROL ============

void moveServo(int angle) {
  if (angle < 0) angle = 0;
  if (angle > 180) angle = 180;
  
  // Smooth movement
  int step = (angle > currentPosition) ? 1 : -1;
  while (currentPosition != angle) {
    currentPosition += step;
    myServo.write(currentPosition);
    delay(5);  // 5ms per degree for smooth motion
  }
  
  currentPosition = angle;
}


// ============ ULTRASONIC SENSOR ============

void readUltrasonic() {
  // Send trigger pulse
  digitalWrite(ULTRASONIC_TRIG, LOW);
  delayMicroseconds(2);
  digitalWrite(ULTRASONIC_TRIG, HIGH);
  delayMicroseconds(10);
  digitalWrite(ULTRASONIC_TRIG, LOW);
  
  // Read echo pulse duration
  long duration = pulseIn(ULTRASONIC_ECHO, HIGH, 30000);  // 30ms timeout
  
  if (duration == 0) {
    // Timeout - no echo received
    lastDistance = 999.0;
    objectDetected = false;
  } else {
    // Calculate distance in cm
    // Speed of sound = 343 m/s = 0.0343 cm/µs
    // Distance = duration * 0.0343 / 2 (round trip)
    lastDistance = duration * 0.0343 / 2.0;
    objectDetected = (lastDistance <= OBJECT_DETECT_DIST);
  }
  
  // Send distance readings periodically (every 1 second)
  static unsigned long lastDistReport = 0;
  if (millis() - lastDistReport >= 1000) {
    Serial.println("DIST:" + String(lastDistance, 1));
    lastDistReport = millis();
  }
  
  // Report object state changes
  if (objectDetected != lastObjectState) {
    if (objectDetected) {
      Serial.println("OBJECT:DETECTED");
    } else {
      Serial.println("OBJECT:CLEARED");
    }
    lastObjectState = objectDetected;
  }
}

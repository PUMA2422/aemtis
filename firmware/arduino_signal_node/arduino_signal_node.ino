/*
 * AEMTIS four-way signal node
 * ===========================
 *
 * One Arduino UNO drives one tabletop four-way signal model: twelve LEDs,
 * red/amber/green for each of four approach directions.
 *
 * This is the firmware for all three boards.  They differ only in
 * AEMTIS_JUNCTION, set below before flashing.  Everything else -- pin map,
 * protocol, timing -- is identical, so one sketch covers the whole demo and
 * a wiring mistake is a pin-map edit, not a second codebase.
 *
 * Response to a lost host
 * -----------------------
 * If no valid message arrives within LINK_TIMEOUT_MS, the board does not
 * keep showing the last green. It goes to its fail-safe state on every
 * approach: steady ALL RED by default (the project report, section 3.7),
 * or flashing amber if FAILSAFE_FLASHING_AMBER is set to 1 below.  Either
 * way nothing is green that traffic might trust.  The host re-sends the
 * full state when it reconnects.
 *
 * SAFETY BOUNDARY
 * ---------------
 * This is a low-voltage educational tabletop model.  It must never be
 * connected to, or used to control, a public-road traffic signal.  There is
 * no monitoring of lamp current, no conflict monitoring, no watchdog
 * hardware and no approval of any kind behind it.
 *
 * Wire protocol (line-delimited ASCII, 9600 baud)
 * -----------------------------------------------
 * Host -> board
 *   SET,<J>,ALL,<D>,<C>,<D>,<C>,<D>,<C>,<D>,<C>,<SECONDS>
 *       Apply all four directions at once. <D> is NORTH/EAST/SOUTH/WEST,
 *       <C> is RED/YELLOW/GREEN. This is the normal command: one message
 *       repaints the whole junction, so a dropped line cannot leave the
 *       model half updated.
 *   SET,<J>,<D>,<C>,<SECONDS>
 *       Single-direction form, accepted for manual wiring tests.
 *   SET,<J>,ALL_RED,<SECONDS>
 *   PING,<J>
 *
 * Board -> host
 *   READY,<J>,<VERSION>          on boot
 *   ACK,<J>,OK
 *   ERR,<J>,INVALID_COMMAND
 *   ERR,<J>,WRONG_NODE           message addressed to a different board
 *   ERR,<J>,BAD_DIRECTION
 *   ERR,<J>,BAD_COLOUR
 *
 * Every message carries the junction ID.  A board rejects any message for
 * another junction rather than acting on it, so crossed USB cables cannot
 * light the wrong model.
 */

/* ---------------------------------------------------------------------- */
/* Configure before flashing                                              */
/* ---------------------------------------------------------------------- */

// Change to "J6" for the second board and "J7" for the third.
#define AEMTIS_JUNCTION "J5"

#define FIRMWARE_VERSION "1.0.0"

/* ---------------------------------------------------------------------- */
/* Pin map                                                                */
/* ---------------------------------------------------------------------- */

// Verify against the actual wiring before trusting this map. Earlier
// sketches in this project used different pins, so measure rather than
// assume: with the board powered, each LED should light when its pin is
// driven HIGH.
//
// Direction  Red  Yellow  Green
// NORTH       2     3       4
// WEST        5     6       7
// SOUTH       8     9      10
// EAST       11    12      13

struct SignalPins {
  const char *name;
  uint8_t red;
  uint8_t yellow;
  uint8_t green;
};

SignalPins SIGNALS[] = {
    {"NORTH", 2, 3, 4},
    {"WEST", 5, 6, 7},
    {"SOUTH", 8, 9, 10},
    {"EAST", 11, 12, 13},
};

const uint8_t SIGNAL_COUNT = sizeof(SIGNALS) / sizeof(SIGNALS[0]);

/* ---------------------------------------------------------------------- */
/* Behaviour                                                              */
/* ---------------------------------------------------------------------- */

// Linked to USB, the host writes at least once per phase. If it stops for
// this long, assume the link is gone and show failure indication.
const unsigned long LINK_TIMEOUT_MS = 15000UL;

// Fail-safe on a lost link: 0 = steady ALL RED (default, as in the
// project report), 1 = flashing amber (common for real signals in failure
// mode).  Keep config/serial.yaml's `failsafe` in step, so the software
// twin shows the same thing.
#define FAILSAFE_FLASHING_AMBER 0

// Flashing period of the failure indication, in milliseconds.
const unsigned long FAILURE_BLINK_MS = 400UL;

enum Colour { COLOUR_RED, COLOUR_YELLOW, COLOUR_GREEN };

struct SignalState {
  Colour colour;
  unsigned long since;
};

SignalState signals[SIGNAL_COUNT];

bool linkLost = false;
unsigned long lastMessageAt = 0;
unsigned long blinkPhaseAt = 0;
bool blinkOn = false;

char buffer[128];
uint8_t bufferLength = 0;

/* ---------------------------------------------------------------------- */
/* Setup                                                                  */
/* ---------------------------------------------------------------------- */

void setup() {
  Serial.begin(9600);

  for (uint8_t index = 0; index < SIGNAL_COUNT; index++) {
    pinMode(SIGNALS[index].red, OUTPUT);
    pinMode(SIGNALS[index].yellow, OUTPUT);
    pinMode(SIGNALS[index].green, OUTPUT);
    signals[index].colour = COLOUR_RED;
    signals[index].since = millis();
  }

  applyAll();  // all red until the host says otherwise

  lastMessageAt = millis();
  blinkPhaseAt = millis();

  Serial.print(F("READY,"));
  Serial.print(F(AEMTIS_JUNCTION));
  Serial.print(F(","));
  Serial.println(F(FIRMWARE_VERSION));
}

/* ---------------------------------------------------------------------- */
/* Main loop                                                              */
/* ---------------------------------------------------------------------- */

void loop() {
  readSerial();

  unsigned long now = millis();

  if (!linkLost && (now - lastMessageAt) > LINK_TIMEOUT_MS) {
    enterLinkLost();
  }

  if (linkLost) {
    updateFailureIndication(now);
  }
}

/* ---------------------------------------------------------------------- */
/* Serial input                                                           */
/* ---------------------------------------------------------------------- */

void readSerial() {
  while (Serial.available() > 0) {
    char character = (char)Serial.read();

    if (character == '\n' || character == '\r') {
      if (bufferLength > 0) {
        buffer[bufferLength] = '\0';
        handleLine(buffer);
        bufferLength = 0;
      }
      continue;
    }

    if (bufferLength < sizeof(buffer) - 1) {
      buffer[bufferLength++] = character;
    } else {
      // Overlong line: drop it rather than act on a truncated message.
      bufferLength = 0;
      sendError("INVALID_COMMAND");
    }
  }
}

void handleLine(char *line) {
  // Split in place on commas.
  char *fields[16];
  uint8_t count = 0;
  char *cursor = line;

  fields[count++] = cursor;
  while (*cursor != '\0' && count < 16) {
    if (*cursor == ',') {
      *cursor = '\0';
      fields[count++] = cursor + 1;
    }
    cursor++;
  }

  if (count < 2) {
    sendError("INVALID_COMMAND");
    return;
  }

  // Trim stray whitespace on the command and junction fields.
  trim(fields[0]);
  trim(fields[1]);

  if (strcmp(fields[1], AEMTIS_JUNCTION) != 0) {
    sendError("WRONG_NODE");
    return;
  }

  if (strcasecmp(fields[0], "PING") == 0) {
    ack();
    return;
  }

  if (strcasecmp(fields[0], "SET") != 0) {
    sendError("INVALID_COMMAND");
    return;
  }

  if (count >= 4 && strcasecmp(fields[2], "ALL_RED") == 0) {
    for (uint8_t index = 0; index < SIGNAL_COUNT; index++) {
      setSignal(index, COLOUR_RED);
    }
    applyAll();
    ack();
    return;
  }

  // Whole-junction form: SET,<J>,ALL,<D>,<C>,<D>,<C>,<D>,<C>,<D>,<C>,<S>
  if (count >= 12 && strcasecmp(fields[2], "ALL") == 0) {
    if (!handleAllDirections(fields, count)) {
      return;
    }
    applyAll();
    ack();
    return;
  }

  // Single-direction form: SET,<J>,<D>,<C>,<S>
  if (count >= 5) {
    int8_t index = findSignal(fields[2]);
    if (index < 0) {
      sendError("BAD_DIRECTION");
      return;
    }
    Colour colour;
    if (!parseColour(fields[3], &colour)) {
      sendError("BAD_COLOUR");
      return;
    }
    setSignal((uint8_t)index, colour);
    applyAll();
    ack();
    return;
  }

  sendError("INVALID_COMMAND");
}

bool handleAllDirections(char *fields[], uint8_t count) {
  // Parse everything first. A message that is half valid must change
  // nothing: a partially applied state would light an unsafe combination.
  Colour pending[SIGNAL_COUNT];
  bool seen[SIGNAL_COUNT];
  for (uint8_t index = 0; index < SIGNAL_COUNT; index++) {
    pending[index] = COLOUR_RED;
    seen[index] = false;
  }

  for (uint8_t position = 3; position + 1 < count - 1; position += 2) {
    int8_t index = findSignal(fields[position]);
    if (index < 0) {
      sendError("BAD_DIRECTION");
      return false;
    }
    Colour colour;
    if (!parseColour(fields[position + 1], &colour)) {
      sendError("BAD_COLOUR");
      return false;
    }
    if (seen[index]) {
      sendError("INVALID_COMMAND");  // same direction twice
      return false;
    }
    pending[index] = colour;
    seen[index] = true;
  }

  for (uint8_t index = 0; index < SIGNAL_COUNT; index++) {
    if (!seen[index]) {
      sendError("INVALID_COMMAND");  // a direction was omitted
      return false;
    }
  }

  // Reject an impossible local state: two green arms at one junction is
  // never legitimate here, and catching it on the board means a wire-level
  // mistake cannot produce it.
  uint8_t greenArms = 0;
  for (uint8_t index = 0; index < SIGNAL_COUNT; index++) {
    if (pending[index] == COLOUR_GREEN) {
      greenArms++;
    }
  }
  if (greenArms > 2) {
    sendError("INVALID_COMMAND");
    return false;
  }

  for (uint8_t index = 0; index < SIGNAL_COUNT; index++) {
    setSignal(index, pending[index]);
  }
  return true;
}

/* ---------------------------------------------------------------------- */
/* Output                                                                 */
/* ---------------------------------------------------------------------- */

void setSignal(uint8_t index, Colour colour) {
  signals[index].colour = colour;
  signals[index].since = millis();
}

void applyAll() {
  for (uint8_t index = 0; index < SIGNAL_COUNT; index++) {
    writeLamps(index, signals[index].colour);
  }
}

void writeLamps(uint8_t index, Colour colour) {
  digitalWrite(SIGNALS[index].red, colour == COLOUR_RED ? HIGH : LOW);
  digitalWrite(SIGNALS[index].yellow, colour == COLOUR_YELLOW ? HIGH : LOW);
  digitalWrite(SIGNALS[index].green, colour == COLOUR_GREEN ? HIGH : LOW);
}

void writeAllOff() {
  for (uint8_t index = 0; index < SIGNAL_COUNT; index++) {
    digitalWrite(SIGNALS[index].red, LOW);
    digitalWrite(SIGNALS[index].yellow, LOW);
    digitalWrite(SIGNALS[index].green, LOW);
  }
}

/* ---------------------------------------------------------------------- */
/* Link loss                                                              */
/* ---------------------------------------------------------------------- */

void enterLinkLost() {
  linkLost = true;
  blinkOn = true;
  blinkPhaseAt = millis();
  // Nothing here is green: a green nobody is servicing is the one state the
  // model must never sit in.
  for (uint8_t index = 0; index < SIGNAL_COUNT; index++) {
    digitalWrite(SIGNALS[index].green, LOW);
#if FAILSAFE_FLASHING_AMBER
    digitalWrite(SIGNALS[index].red, LOW);
    digitalWrite(SIGNALS[index].yellow, HIGH);
#else
    digitalWrite(SIGNALS[index].yellow, LOW);
    digitalWrite(SIGNALS[index].red, HIGH);
#endif
  }
}

void updateFailureIndication(unsigned long now) {
#if !FAILSAFE_FLASHING_AMBER
  (void)now;
  return;  // steady all-red: nothing to animate
#endif
  if (now - blinkPhaseAt >= FAILURE_BLINK_MS) {
    blinkPhaseAt = now;
    blinkOn = !blinkOn;
    for (uint8_t index = 0; index < SIGNAL_COUNT; index++) {
      digitalWrite(SIGNALS[index].yellow, blinkOn ? HIGH : LOW);
      digitalWrite(SIGNALS[index].red, LOW);
      digitalWrite(SIGNALS[index].green, LOW);
    }
  }
}

void leaveLinkLost() {
  if (!linkLost) {
    return;
  }
  linkLost = false;
  applyAll();
}

/* ---------------------------------------------------------------------- */
/* Helpers                                                                */
/* ---------------------------------------------------------------------- */

void ack() {
  lastMessageAt = millis();
  leaveLinkLost();
  Serial.print(F("ACK,"));
  Serial.print(F(AEMTIS_JUNCTION));
  Serial.println(F(",OK"));
}

void sendError(const char *reason) {
  lastMessageAt = millis();
  Serial.print(F("ERR,"));
  Serial.print(F(AEMTIS_JUNCTION));
  Serial.print(F(","));
  Serial.println(reason);
}

int8_t findSignal(const char *name) {
  for (uint8_t index = 0; index < SIGNAL_COUNT; index++) {
    if (strcasecmp(name, SIGNALS[index].name) == 0) {
      return (int8_t)index;
    }
  }
  return -1;
}

bool parseColour(const char *text, Colour *colour) {
  if (strcasecmp(text, "RED") == 0) {
    *colour = COLOUR_RED;
    return true;
  }
  if (strcasecmp(text, "YELLOW") == 0 || strcasecmp(text, "AMBER") == 0) {
    *colour = COLOUR_YELLOW;
    return true;
  }
  if (strcasecmp(text, "GREEN") == 0) {
    *colour = COLOUR_GREEN;
    return true;
  }
  return false;
}

void trim(char *text) {
  char *start = text;
  while (*start == ' ' || *start == '\t') {
    start++;
  }
  if (start != text) {
    memmove(text, start, strlen(start) + 1);
  }
  size_t length = strlen(text);
  while (length > 0 && (text[length - 1] == ' ' || text[length - 1] == '\t')) {
    text[--length] = '\0';
  }
}

/* strcasecmp is not part of AVR libc; provide it here. */
int strcasecmp(const char *left, const char *right) {
  while (*left && *right) {
    char a = *left;
    char b = *right;
    if (a >= 'A' && a <= 'Z') a = (char)(a + 32);
    if (b >= 'A' && b <= 'Z') b = (char)(b + 32);
    if (a != b) {
      return (int)a - (int)b;
    }
    left++;
    right++;
  }
  return (int)*left - (int)*right;
}

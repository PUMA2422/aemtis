/*
 * AEMTIS ESP32-CAM stream node
 * ============================
 *
 * One ESP32-CAM serves one MJPEG stream to the host computer, which runs
 * the detection model.  All inference happens on the host -- this board
 * only captures and serves frames, because the original project scope puts
 * YOLO on the laptop and the ESP32 has neither the memory nor the speed for
 * it.
 *
 * Endpoint contract
 * -----------------
 * The host's `config/application.yaml` expects:
 *
 *   stream_url: "http://192.168.4.1:81/stream"
 *
 * so this sketch serves:
 *
 *   http://<board>/stream     multipart/x-mixed-replace MJPEG stream
 *   http://<board>/snapshot   one JPEG, for a quick check in a browser
 *   http://<board>/status     JSON health, for the runbook
 *
 * Port 81 rather than 80 is deliberate: it is what the stock Espressif
 * CameraWebServer example uses for the stream, so a board already flashed
 * with that example will work with this host unchanged during bench
 * testing, and swapping to this trimmed sketch does not move the URL.
 *
 * Network mode
 * ------------
 * NET_MODE_AP (default) makes the board its own access point at
 * 192.168.4.1, with no router involved.  That is the setting the host
 * configuration assumes and the most reliable one at a demonstration: it
 * cannot be broken by a venue's Wi-Fi password or captive portal.
 *
 * Set NET_MODE_STA to join an existing network instead, and change
 * `stream_url` in config/application.yaml to whatever address the board
 * is given.  The board prints that address on the serial monitor at
 * boot; it also accepts `--probe` from scripts/list_serial_ports.py.
 *
 * Missing camera behaviour
 * ------------------------
 * If the camera does not initialise, the board does NOT reboot in a loop
 * and does NOT flood the network.  It serves /status with an error field
 * and returns 503 for /stream.  The host reports the camera as unavailable
 * and every junction keeps using simulator observations, which is the same path
 * used when no camera is attached at all.
 *
 * SAFETY BOUNDARY
 * ---------------
 * This is a low-voltage educational tabletop model.  It must never be used
 * to control a public-road traffic signal.  Camera counts are advisory
 * here and are blended with simulator data, never substituted for it.
 *
 * Board support
 * -------------
 * Written for the "AI Thinker ESP32-CAM" board definition.  Other ESP32-CAM
 * boards use different camera pins; change CAMERA_MODEL below and the pin
 * block if yours differs.  See ESP32_CAM.md.
 */

#include "esp_camera.h"
#include <WiFi.h>
#include <WebServer.h>

/* ---------------------------------------------------------------------- */
/* Configure before flashing                                              */
/* ---------------------------------------------------------------------- */

// Board: "AI Thinker ESP32-CAM" from the Arduino board manager.
#define CAMERA_MODEL_AI_THINKER

#define NET_MODE_AP   1
#define NET_MODE_STA  2

// SoftAP credentials.  The board is its own network, so this is a bench
// password, not a secret -- do not reuse it anywhere that matters.
#define NET_MODE          NET_MODE_AP
#define AP_SSID            "AEMTIS-CAM"
#define AP_PASSWORD        "aemtis1234"
#define STA_SSID           "your-network"
#define STA_PASSWORD       "your-password"

#define FIRMWARE_VERSION   "1.0.0"

// 0 = maximum JPEG quality, 63 = worst.  Lower numbers give better frames
// and fewer fps over Wi-Fi; 12 is a reasonable balance at VGA.
#define JPEG_QUALITY       12

// Frames per second ceiling.  The host drops anything faster than its own
// process interval anyway, so a high ceiling only costs bandwidth.
#define MAX_FPS            15

/* ---------------------------------------------------------------------- */
/* Camera pins (AI Thinker ESP32-CAM)                                     */
/* ---------------------------------------------------------------------- */

#if defined(CAMERA_MODEL_AI_THINKER)
#define PWDN_GPIO_NUM     32
#define RESET_GPIO_NUM    -1
#define XCLK_GPIO_NUM      0
#define SIOD_GPIO_NUM     26
#define SIOC_GPIO_NUM     27
#define Y9_GPIO_NUM       35
#define Y8_GPIO_NUM       34
#define Y7_GPIO_NUM       39
#define Y6_GPIO_NUM       36
#define Y5_GPIO_NUM       21
#define Y4_GPIO_NUM       19
#define Y3_GPIO_NUM       18
#define Y2_GPIO_NUM        5
#define VSYNC_GPIO_NUM    25
#define HREF_GPIO_NUM     23
#define PCLK_GPIO_NUM     22
#else
#error "Select a camera model: only AI Thinker is defined in this sketch."
#endif

/* ---------------------------------------------------------------------- */
/* State                                                                  */
/* ---------------------------------------------------------------------- */

WebServer server(81);

bool cameraReady = false;
String cameraError = "";
unsigned long bootAt = 0;
unsigned long framesServed = 0;
unsigned long streamClients = 0;

const char *BOUNDARY = "aemtisframe";

/* ---------------------------------------------------------------------- */
/* Handlers                                                               */
/* ---------------------------------------------------------------------- */

void handleRoot() {
  String html = "<!doctype html><meta charset=utf-8>";
  html += "<title>AEMTIS ESP32-CAM</title>";
  html += "<h2>AEMTIS ESP32-CAM</h2>";
  html += "<p>Camera: ";
  html += cameraReady ? "ready" : String("not ready - ") + cameraError;
  html += "</p><ul>";
  html += "<li><a href=/stream>/stream</a> - MJPEG</li>";
  html += "<li><a href=/snapshot>/snapshot</a> - one JPEG</li>";
  html += "<li><a href=/status>/status</a> - JSON health</li>";
  html += "</ul>";
  html += "<img src=/stream width=480>";
  server.send(200, "text/html", html);
}

void handleStatus() {
  unsigned long uptime = (millis() - bootAt) / 1000UL;
  String json = "{";
  json += "\"firmware\":\"" FIRMWARE_VERSION "\",";
  json += "\"camera_ready\":";
  json += cameraReady ? "true" : "false";
  json += ",\"camera_error\":\"";
  json += cameraError;
  json += "\",";
  json += "\"ip\":\"" + (WiFi.getMode() == WIFI_AP ? WiFi.softAPIP().toString()
                                                 : WiFi.localIP().toString()) + "\",";
  json += "\"uptime_s\":" + String(uptime) + ",";
  json += "\"frames_served\":" + String(framesServed) + ",";
  json += "\"stream_clients\":" + String(streamClients);
  json += "}";
  server.send(cameraReady ? 200 : 503, "application/json", json);
}

void handleSnapshot() {
  if (!cameraReady) {
    server.send(503, "text/plain", "camera not initialised");
    return;
  }
  camera_fb_t *frame = esp_camera_fb_get();
  if (frame == NULL) {
    server.send(503, "text/plain", "capture failed");
    return;
  }
  server.sendHeader("Content-Disposition", "inline; filename=snapshot.jpg");
  server.send_P(200, "image/jpeg", (const char *)frame->buf, frame->len);
  esp_camera_fb_return(frame);
}

void handleStream() {
  if (!cameraReady) {
    server.send(503, "text/plain", "camera not initialised");
    return;
  }

  WiFiClient client = server.client();
  client.setNoDelay(true);

  client.print("HTTP/1.1 200 OK\r\n");
  client.print("Content-Type: multipart/x-mixed-replace; boundary=");
  client.print(BOUNDARY);
  client.print("\r\n");
  client.print("Cache-Control: no-cache, no-store, must-revalidate\r\n");
  client.print("Pragma: no-cache\r\n");
  client.print("Connection: close\r\n\r\n");

  streamClients++;

  // The host closes the connection when it stops reading.  Every write is
  // checked, so a vanished client ends the loop instead of hanging the
  // server for the next one.
  const unsigned long frameIntervalMs = 1000UL / MAX_FPS;
  while (client.connected()) {
    unsigned long started = millis();

    camera_fb_t *frame = esp_camera_fb_get();
    if (frame == NULL) {
      // A capture that fails is usually a transient DMA problem.  Back off
      // briefly rather than spinning on a broken sensor.
      delay(50);
      continue;
    }

    client.print("--");
    client.print(BOUNDARY);
    client.print("\r\nContent-Type: image/jpeg\r\nContent-Length: ");
    client.print(frame->len);
    client.print("\r\n\r\n");
    size_t written = client.write(frame->buf, frame->len);
    client.print("\r\n");
    esp_camera_fb_return(frame);

    if (written == 0) {
      break;
    }
    framesServed++;

    unsigned long elapsed = millis() - started;
    if (elapsed < frameIntervalMs) {
      delay(frameIntervalMs - elapsed);
    }
  }

  streamClients--;
  client.stop();
}

/* ---------------------------------------------------------------------- */
/* Setup                                                                  */
/* ---------------------------------------------------------------------- */

void initCamera() {
  // Zero every field first.  Newer esp32-camera versions add fields (for
  // example jpeg_buffer_size, where 0 means "default"); left uninitialised
  // they hold stack garbage, and the driver then tries to allocate an
  // absurd frame buffer ("frame buffer malloc failed").
  camera_config_t config = {};
  config.ledc_channel = LEDC_CHANNEL_0;
  config.ledc_timer = LEDC_TIMER_0;
  config.pin_d0 = Y2_GPIO_NUM;
  config.pin_d1 = Y3_GPIO_NUM;
  config.pin_d2 = Y4_GPIO_NUM;
  config.pin_d3 = Y5_GPIO_NUM;
  config.pin_d4 = Y6_GPIO_NUM;
  config.pin_d5 = Y7_GPIO_NUM;
  config.pin_d6 = Y8_GPIO_NUM;
  config.pin_d7 = Y9_GPIO_NUM;
  config.pin_xclk = XCLK_GPIO_NUM;
  config.pin_pclk = PCLK_GPIO_NUM;
  config.pin_vsync = VSYNC_GPIO_NUM;
  config.pin_href = HREF_GPIO_NUM;
  config.pin_sccb_sda = SIOD_GPIO_NUM;
  config.pin_sccb_scl = SIOC_GPIO_NUM;
  config.pin_pwdn = PWDN_GPIO_NUM;
  config.pin_reset = RESET_GPIO_NUM;
  config.xclk_freq_hz = 20000000;
  config.frame_size = FRAMESIZE_VGA;
  config.pixel_format = PIXFORMAT_JPEG;
  config.grab_mode = CAMERA_GRAB_LATEST;
  config.fb_location = CAMERA_FB_IN_PSRAM;
  config.jpeg_quality = JPEG_QUALITY;
  config.fb_count = 1;

  // Two frame buffers need PSRAM.  Asking for two without it is a boot
  // failure on some boards, so only do it when PSRAM is actually there.
  if (psramFound()) {
    config.fb_count = 2;
    config.jpeg_quality = JPEG_QUALITY;
    Serial.println(F("PSRAM found: two VGA frame buffers in PSRAM"));
  } else {
    // No PSRAM (or not detected): the frame buffer must live in internal
    // RAM, as in Espressif's CameraWebServer example.  Asking for PSRAM
    // here fails with "frame buffer malloc failed".  One VGA JPEG buffer
    // fits in internal RAM.
    config.fb_location = CAMERA_FB_IN_DRAM;
    config.fb_count = 1;
    Serial.println(F("No PSRAM: one VGA frame buffer in internal RAM"));
  }

  // One line of memory facts: a failed frame-buffer allocation is far
  // easier to diagnose with these on the serial monitor.
  Serial.printf("PSRAM %u bytes (%u free), internal heap %u free, largest block %u\n",
                (unsigned)ESP.getPsramSize(), (unsigned)ESP.getFreePsram(),
                (unsigned)ESP.getFreeHeap(), (unsigned)ESP.getMaxAllocHeap());

  esp_err_t error = esp_camera_init(&config);
  if (error != ESP_OK) {
    cameraReady = false;
    cameraError = "esp_camera_init failed: 0x" + String(error, HEX);
    return;
  }

  sensor_t *sensor = esp_camera_sensor_get();
  if (sensor != NULL) {
    // Modest sharpening and a slightly warm white balance; traffic scenes
    // are usually high contrast and flat light benefits from it.
    sensor->set_brightness(sensor, 0);
    sensor->set_contrast(sensor, 1);
    sensor->set_saturation(sensor, 0);
    sensor->set_whitebal(sensor, 1);
    sensor->set_awb_gain(sensor, 1);
    sensor->set_gain_ctrl(sensor, 1);
    sensor->set_vflip(sensor, 0);
    sensor->set_hmirror(sensor, 0);
  }

  cameraReady = true;
}

void initNetwork() {
  WiFi.mode(WIFI_AP);
  WiFi.softAP(AP_SSID, AP_PASSWORD);
  Serial.print(F("AP "));
  Serial.print(AP_SSID);
  Serial.print(F(" -> http://"));
  Serial.print(WiFi.softAPIP());
  Serial.println(F(":81/stream"));
}

void initNetworkSTA() {
  WiFi.mode(WIFI_STA);
  WiFi.begin(STA_SSID, STA_PASSWORD);
  Serial.print(F("Joining "));
  Serial.print(STA_SSID);

  unsigned long deadline = millis() + 20000UL;
  while (WiFi.status() != WL_CONNECTED && millis() < deadline) {
    delay(500);
    Serial.print('.');
  }
  Serial.println();

  if (WiFi.status() == WL_CONNECTED) {
    Serial.print(F("STA -> http://"));
    Serial.print(WiFi.localIP());
    Serial.println(F(":81/stream"));
  } else {
    // Fall back to the access point rather than being unreachable.  The
    // host's configured URL is the AP address, so this also means a failed
    // join still leaves a working demonstration.
    Serial.println(F("STA join failed; falling back to access point"));
    WiFi.mode(WIFI_AP);
    WiFi.softAP(AP_SSID, AP_PASSWORD);
    Serial.print(F("AP -> http://"));
    Serial.print(WiFi.softAPIP());
    Serial.println(F(":81/stream"));
  }
}

void setup() {
  Serial.begin(115200);
  delay(300);

  bootAt = millis();

  Serial.println();
  Serial.println(F("AEMTIS ESP32-CAM " FIRMWARE_VERSION));

  initCamera();
  if (cameraReady) {
    Serial.println(F("Camera initialised"));
  } else {
    Serial.print(F("Camera NOT initialised: "));
    Serial.println(cameraError);
    Serial.println(F("The stream endpoint will answer 503 and the host"));
    Serial.println(F("will keep using simulator observations."));
  }

#if NET_MODE == NET_MODE_AP
  initNetwork();
#else
  initNetworkSTA();
#endif

  server.on("/", handleRoot);
  server.on("/stream", handleStream);
  server.on("/snapshot", handleSnapshot);
  server.on("/status", handleStatus);
  server.onNotFound([]() {
    server.send(404, "text/plain", "not found");
  });

  server.begin();
  Serial.println(F("HTTP server listening on port 81"));
}

void loop() {
  server.handleClient();
  delay(1);
}

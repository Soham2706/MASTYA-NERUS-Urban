import json
import logging
import signal
import threading

from queue import Queue, Empty, Full

import requests
import paho.mqtt.client as mqtt

from backend.config import (
    API_URL,
    MQTT_BROKER,
    MQTT_PORT,
    MQTT_TOPIC,
    MQTT_USERNAME,
    MQTT_PASSWORD,
    MQTT_KEEPALIVE
)


logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(message)s"
)

logger = logging.getLogger("MATSYA-MQTT")


class MQTTClient:

    def __init__(self):
        self.broker = MQTT_BROKER
        self.port = MQTT_PORT
        self.topic = MQTT_TOPIC

        self.api_endpoint = (
            API_URL.rstrip("/") + "/telemetry"
        )

        self.running = threading.Event()
        self.connected = threading.Event()

        self.message_queue = Queue(maxsize=1000)

        self.worker_thread = None

        self.session = requests.Session()

        self.client = mqtt.Client(
            callback_api_version=mqtt.CallbackAPIVersion.VERSION2,
            client_id="matsya-mqtt-bridge",
            protocol=mqtt.MQTTv311,
            clean_session=True
        )
        if MQTT_USERNAME:
            self.client.username_pw_set(
                MQTT_USERNAME,
                MQTT_PASSWORD
            )
        self.client.reconnect_delay_set(
            min_delay=1,
            max_delay=60
        )

        self.client.on_connect = self.on_connect
        self.client.on_disconnect = self.on_disconnect
        self.client.on_message = self.on_message
        self.client.on_subscribe = self.on_subscribe
    def on_connect(
        self,
        client,
        userdata,
        flags,
        reason_code,
        properties
    ):
        if reason_code == 0:
            self.connected.set()

            logger.info(
                "Connected to MQTT broker %s:%s",
                self.broker,
                self.port
            )

            result, message_id = client.subscribe(
                self.topic,
                qos=1
            )

            if result == mqtt.MQTT_ERR_SUCCESS:
                logger.info(
                    "Subscription requested: %s",
                    self.topic
                )

            else:
                logger.error(
                    "MQTT subscription request failed: %s",
                    result
                )

        else:
            self.connected.clear()

            logger.error(
                "MQTT connection rejected: %s",
                reason_code
            )
    def on_subscribe(
        self,
        client,
        userdata,
        message_id,
        reason_code_list,
        properties
    ):
        if any(
            code.is_failure
            for code in reason_code_list
        ):
            logger.error(
                "MQTT subscription rejected"
            )

        else:
            logger.info(
                "MQTT subscription confirmed: %s",
                self.topic
            )
    def on_disconnect(
        self,
        client,
        userdata,
        disconnect_flags,
        reason_code,
        properties
    ):
        self.connected.clear()

        if self.running.is_set():
            logger.warning(
                "MQTT disconnected: %s. "
                "Automatic reconnection enabled.",
                reason_code
            )

        else:
            logger.info(
                "MQTT client disconnected"
            )
    @staticmethod
    def validate_message(payload):
        if not isinstance(payload, dict):
            raise ValueError(
                "MQTT payload must be a JSON object"
            )

        required_fields = (
            "station_id",
            "sequence",
            "water_level_cm",
            "critical_switch",
            "battery_percent"
        )

        for field in required_fields:
            if field not in payload:
                raise ValueError(
                    f"Missing telemetry field: {field}"
                )

        station_id = payload["station_id"]

        if (
            not isinstance(station_id, str)
            or not station_id.strip()
        ):
            raise ValueError(
                "Invalid station ID"
            )

        sequence = payload["sequence"]

        if (
            not isinstance(sequence, int)
            or isinstance(sequence, bool)
            or sequence < 0
        ):
            raise ValueError(
                "Invalid packet sequence"
            )

        if not isinstance(
            payload["critical_switch"],
            bool
        ):
            raise ValueError(
                "Critical switch must be boolean"
            )

        return {
            **payload,

            "station_id": station_id.strip(),

           

            "source": "gateway",

            "sensor_status": payload.get(
                "sensor_status",
                "OK"
            )
        }
    def on_message(
        self,
        client,
        userdata,
        message
    ):
        if not self.running.is_set():
            return

        try:
            if len(message.payload) > 16384:
                raise ValueError(
                    "MQTT payload exceeds size limit"
                )

            if message.retain:
                logger.warning(
                    "Retained telemetry ignored: %s",
                    message.topic
                )

                return

            payload = json.loads(
                message.payload.decode("utf-8")
            )

            telemetry = self.validate_message(
                payload
            )

            topic_parts = message.topic.split("/")

            if len(topic_parts) >= 3:
                topic_station = topic_parts[2]

                if topic_station != telemetry["station_id"]:
                    raise ValueError(
                        "MQTT topic and station ID mismatch"
                    )

            self.message_queue.put_nowait(
                telemetry
            )

            logger.info(
                "Telemetry received | Station: %s | Sequence: %s",
                telemetry["station_id"],
                telemetry["sequence"]
            )

        except Full:
            logger.error(
                "Telemetry queue full. Incoming packet dropped."
            )

        except (
            UnicodeDecodeError,
            json.JSONDecodeError,
            ValueError
        ) as exc:
            logger.warning(
                "Invalid MQTT message on %s: %s",
                message.topic,
                exc
            )

        except Exception:
            logger.exception(
                "Unexpected MQTT message processing error"
            )

    def forward_telemetry(
        self,
        telemetry,
        max_attempts=3
    ):
        station_id = telemetry["station_id"]
        sequence = telemetry["sequence"]

        for attempt in range(1, max_attempts + 1):

            try:
                response = self.session.post(
                    self.api_endpoint,
                    json=telemetry,
                    timeout=(3, 10)
                )

                if response.status_code in (200, 201):

                    result = response.json()

                    if not result.get("success", False):
                        logger.error(
                            "Backend rejected telemetry: %s",
                            result.get("message")
                        )

                        return False

                    data = result.get("data") or {}

                    if data.get("duplicate", False):
                        logger.info(
                            "Duplicate packet ignored | "
                            "Station: %s | Sequence: %s",
                            station_id,
                            sequence
                        )

                    else:
                        logger.info(
                            "Telemetry forwarded | "
                            "Station: %s | Sequence: %s",
                            station_id,
                            sequence
                        )

                        analysis = data.get(
                            "analysis"
                        ) or {}

                        severity = analysis.get(
                            "severity"
                        ) or {}

                        if severity.get(
                            "requires_alert",
                            False
                        ):
                            logger.warning(
                                "Drainage alert | "
                                "Station: %s | "
                                "Severity: %s | Score: %s",
                                station_id,
                                severity.get("level"),
                                severity.get("score")
                            )

                    return True

                if (
                    response.status_code >= 500
                    or response.status_code in (408, 429)
                ):
                    logger.warning(
                        "Temporary backend failure: HTTP %s",
                        response.status_code
                    )

                else:
                    logger.error(
                        "Telemetry rejected | "
                        "Station: %s | HTTP %s | %s",
                        station_id,
                        response.status_code,
                        response.text[:500]
                    )

                    return False

            except requests.RequestException as exc:
                logger.warning(
                    "Backend request failed "
                    "(attempt %s/%s): %s",
                    attempt,
                    max_attempts,
                    exc
                )

            except ValueError as exc:
                logger.warning(
                    "Invalid backend response: %s",
                    exc
                )

            if attempt < max_attempts:
                delay = min(
                    2 ** (attempt - 1),
                    10
                )

                if not self.running.is_set():
                    break

                threading.Event().wait(delay)

        logger.error(
            "Telemetry forwarding failed | "
            "Station: %s | Sequence: %s",
            station_id,
            sequence
        )

        return False

    def process_queue(self):
        logger.info(
            "Telemetry processing worker started"
        )

        while (
            self.running.is_set()
            or not self.message_queue.empty()
        ):
            try:
                telemetry = self.message_queue.get(
                    timeout=1
                )

            except Empty:
                continue

            try:
                self.forward_telemetry(
                    telemetry
                )

            except Exception:
                logger.exception(
                    "Telemetry forwarding error"
                )

            finally:
                self.message_queue.task_done()

        logger.info(
            "Telemetry processing worker stopped"
        )

    def start(self):
        if self.running.is_set():
            logger.warning(
                "MQTT bridge is already running"
            )

            return

        self.running.set()

        logger.info(
            "Starting MATSYA MQTT bridge"
        )

        logger.info(
            "Broker: %s:%s",
            self.broker,
            self.port
        )

        logger.info(
            "Topic: %s",
            self.topic
        )

        logger.info(
            "Backend endpoint: %s",
            self.api_endpoint
        )

        self.worker_thread = threading.Thread(
            target=self.process_queue,
            name="matsya-telemetry-worker",
            daemon=True
        )

        self.worker_thread.start()

        try:
            self.client.connect_async(
                self.broker,
                self.port,
                MQTT_KEEPALIVE
            )

            result = self.client.loop_start()

            if result != mqtt.MQTT_ERR_SUCCESS:
                raise RuntimeError(
                    f"MQTT network loop failed: {result}"
                )

        except Exception:
            logger.exception(
                "Unable to start MQTT bridge"
            )

            self.stop()
            raise

    def stop(self):
        if not self.running.is_set():
            return

        logger.info(
            "Stopping MATSYA MQTT bridge"
        )

        self.running.clear()

        try:
            self.client.disconnect()
            self.client.loop_stop()

        except Exception:
            logger.exception(
                "MQTT shutdown error"
            )

        if self.worker_thread is not None:
            self.worker_thread.join(timeout=30)

        if (
            self.worker_thread is not None
            and self.worker_thread.is_alive()
        ):
            logger.warning(
                "Shutdown timeout reached. "
                "Queued telemetry may remain unprocessed."
            )

        else:
            self.session.close()

        self.connected.clear()

        logger.info(
            "MATSYA MQTT bridge stopped"
        )

    def get_status(self):
        return {
            "service": "MATSYA MQTT Bridge",
            "running": self.running.is_set(),
            "connected": self.connected.is_set(),
            "broker": self.broker,
            "port": self.port,
            "topic": self.topic,
            "qos": 1,
            "queued_messages": self.message_queue.qsize(),
            "queue_capacity": self.message_queue.maxsize,
            "api_endpoint": self.api_endpoint,
            "authentication_enabled": bool(MQTT_USERNAME)
        }
def main():
    bridge = MQTTClient()

    shutdown_event = threading.Event()

    def handle_shutdown(signum, frame):
        shutdown_event.set()

    signal.signal(
        signal.SIGINT,
        handle_shutdown
    )

    signal.signal(
        signal.SIGTERM,
        handle_shutdown
    )

    try:
        bridge.start()

        while not shutdown_event.wait(timeout=1):
            pass

    except KeyboardInterrupt:
        pass

    finally:
        bridge.stop()


if __name__ == "__main__":
    main()
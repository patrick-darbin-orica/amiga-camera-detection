#!/usr/bin/env python3
from __future__ import annotations

import argparse
import asyncio
import logging
import os
from pathlib import Path
from typing import Literal

import cv2
from ultralytics import YOLO
from turbojpeg import TurboJPEG

# before any Kivy imports
os.environ["KIVY_NO_ARGS"] = "1"

from farm_ng.canbus.canbus_pb2 import Twist2d
from farm_ng.canbus.packet import AmigaTpdo1, AmigaControlState
from farm_ng.core.event_client import EventClient
from farm_ng.core.event_service_pb2 import (
    EventServiceConfig,
    EventServiceConfigList,
    SubscribeRequest,
)
from farm_ng.core.events_file_reader import payload_to_protobuf, proto_from_json_file
from farm_ng.core.uri_pb2 import Uri
from farm_ng.gps import gps_pb2

# Kivy config
from kivy.config import Config
Config.set("graphics", "resizable", False)
Config.set("graphics", "width", "1280")
Config.set("graphics", "height", "800")
Config.set("graphics", "fullscreen", "false")
Config.set("input", "mouse", "mouse,disable_on_activity")
Config.set("kivy", "keyboard_mode", "systemanddock")

# Kivy imports
from kivy.app import App
from kivy.lang.builder import Builder
from kivy.graphics.texture import Texture
from kivy.properties import StringProperty

logger = logging.getLogger("amiga.apps.camera")


class CameraApp(App):
    # these become bound to Labels in the KV
    amiga_state = StringProperty("???")
    amiga_speed = StringProperty("???")
    amiga_rate  = StringProperty("???")
    gps_status  = StringProperty("Waiting for GPS...")

    STREAM_NAMES = ["rgb"]

    def __init__(
        self, 
        service_config: EventServiceConfig
    ) -> None:
        super().__init__()
        
        self.service_config = service_config
        
        self.async_tasks: list[asyncio.Task] = []
        
        self.image_decoder = TurboJPEG()
        
        self.view_name = "rgb"
        
        self.max_speed: float = 1.0
        self.max_angular_rate: float = 1.0
        
        self.frame_queues = {
            name: asyncio.Queue(maxsize=1) for name in self.STREAM_NAMES
        }

    def build(self):
        return Builder.load_file("res/main.kv")

    def on_exit_btn(self) -> None:
        """Kills the running kivy application."""
        for task in self.tasks:
            task.cancel()
        App.get_running_app().stop()

    def update_view(self, view_name: str):
        self.view_name = view_name

    async def app_func(self):
        async def run_wrapper() -> None:
            # we don't actually need to set asyncio as the lib because it is
            # the default, but it doesn't hurt to be explicit
            await self.async_run(async_lib="asyncio")
            for task in self.tasks:
                task.cancel()

        # load configs
        config_list = proto_from_json_file(
            self.service_config, EventServiceConfigList()
        )

        oak0_client: EventClient | None = None
        canbus_client: EventClient | None = None
        gps_client: EventClient | None = None

        for config in config_list.configs:
            if config.name == "oak0":
                oak0_client = EventClient(config)
            elif config.name == "canbus":
                canbus_client = EventClient(config)
            elif config.name == "gps":
                gps_client = EventClient(config)

        # Confirm that EventClients were created for all required services
        if None in [oak0_client, canbus_client, gps_client]:
            raise RuntimeError(f"No {config} service config in {self.service_config}")

        # schedule all tasks
        self.tasks = []
        for view in self.STREAM_NAMES:
            self.tasks.append(asyncio.create_task(self.stream_camera(oak0_client, view)))
            self.tasks.append(asyncio.create_task(self.inference_loop(view)))
            self.tasks.append(asyncio.create_task(self.pose_listener(canbus_client)))
            self.tasks.append(asyncio.create_task(self.gps_listener(gps_client)))

        return await asyncio.gather(run_wrapper(), *self.tasks)

    async def stream_camera(
        self, 
        oak_client: EventClient, 
        view_name: str
        ) -> None:
        
        """Subscribes to the camera service and populates the tabbed panel with all 4 image streams."""
        while self.root is None:
            await asyncio.sleep(0.01)
            
        rate = oak_client.config.subscriptions[0].every_n
        
        async for event, payload in oak_client.subscribe(
            SubscribeRequest(uri=Uri(path=f"oak/0/{view_name}"), every_n=rate),
            decode=False,
        ):
            try:
                message = payload_to_protobuf(event, payload)
                img = self.image_decoder.decode(message.image_data)
            except Exception:
                continue
            q = self.frame_queues[view_name]
            if not q.empty():
                _ = q.get_nowait()
            await q.put(img)

    async def inference_loop(self, view_name: str):
        # load once
        if not hasattr(self, "yolo"):
            self.yolo = YOLO("models/yolo11n.engine", task="detect")

        while self.root is None:
            await asyncio.sleep(0.01)

        while True:
            img = await self.frame_queues[view_name].get()
            if view_name != self.view_name:
                continue

            rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
            res = self.yolo.predict(source=rgb, device=0, imgsz=(640, 640), verbose=False)[0]
            for box in res.boxes:
                x1, y1, x2, y2 = map(int, box.xyxy[0])
                cls_id = int(box.cls[0])
                conf   = float(box.conf[0])
                label  = f"{self.yolo.names[cls_id]} {conf:.2f}"
                cv2.rectangle(img, (x1, y1), (x2, y2), (0,255,0), 2)
                cv2.putText(img, label, (x1, y1-10),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0,255,0), 2)

            tex = Texture.create(size=(img.shape[1], img.shape[0]), icolorfmt="bgr")
            tex.flip_vertical()
            tex.blit_buffer(bytes(img.data), colorfmt="bgr", bufferfmt="ubyte", mipmap_generation=False)
            self.root.ids[view_name].texture = tex

    async def pose_listener(self, canbus_client: EventClient, period: float = 0.02):
        while self.root is None:
            await asyncio.sleep(0.01)

        rate = canbus_client.config.subscriptions[0].every_n
        async for event, payload in canbus_client.subscribe(
            SubscribeRequest(uri=Uri(path="/state"), every_n=rate),
            decode=False,
        ):
            message = payload_to_protobuf(event, payload)
            tpdo1 = AmigaTpdo1.from_proto(message.amiga_tpdo1)

            # update the three bound properties
            self.amiga_state = tpdo1.state.name
            self.amiga_speed = f"{tpdo1.meas_speed:.4f}"
            self.amiga_rate  = f"{tpdo1.meas_ang_rate:.4f}"
            
            await asyncio.sleep(period)
    async def gps_listener(self, gps_client: EventClient):
        # wait until UI is built
        while self.root is None:
            await asyncio.sleep(0.01)

        # grab the configured subscription
        gps_sub = gps_client.config.subscriptions[0]

        # decode=True gives you a protobuf msg, not raw bytes
        async for _event, msg in gps_client.subscribe(gps_sub, decode=True):
            # dispatch based on the protobuf type…
            if isinstance(msg, gps_pb2.GpsFrame):
                # msg.latitude, msg.longitude, msg.altitude, etc.
                self.gps_status = (
                    f"Lat: {msg.latitude:.6f}  "
                    f"Lon: {msg.longitude:.6f}  "
                    f"Spd: {msg.ground_speed:.2f} m/s"
                )
            elif isinstance(msg, gps_pb2.RelativePositionFrame):
                # you could show relative pose if you prefer
                self.gps_status = (
                    f"Rel N:{msg.relative_pose_north:.2f} m  "
                    f"E:{msg.relative_pose_east:.2f} m"
                )
            elif isinstance(msg, gps_pb2.EcefCoordinates):
                # maybe not needed for a UI label…
                self.gps_status = (
                    f"ECEF x:{msg.x:.0f} y:{msg.y:.0f} z:{msg.z:.0f}"
                )
            await asyncio.sleep(0)  # yield to the event loop

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--service-config", type=Path, default="service_config.json")
    parser.add_argument("--engine", type=Path, default="models/yolo11n.engine")
    
    args = parser.parse_args()
    
    loop = asyncio.get_event_loop()
    try:
        loop.run_until_complete(CameraApp(args.service_config).app_func())
    except asyncio.CancelledError:
        pass
    loop.close()


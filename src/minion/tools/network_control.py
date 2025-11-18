"""Network device discovery and control tools."""

import asyncio
import socket
from typing import Any

from langchain_core.tools import tool
from pydantic import BaseModel, Field

from minion.utils.logger import get_logger
from minion.utils.config import get_settings

logger = get_logger(__name__)


class DeviceInfo(BaseModel):
    """Information about a discovered network device."""

    name: str
    ip_address: str
    device_type: str
    manufacturer: str | None = None
    model: str | None = None
    location: str | None = None
    services: list[str] = Field(default_factory=list)
    controllable: bool = False


class NetworkDeviceTool:
    """Tool for discovering and controlling network devices."""

    def __init__(self):
        self._discovered_devices: dict[str, DeviceInfo] = {}
        self._settings = get_settings()

    async def discover_upnp_devices(self) -> list[DeviceInfo]:
        """Discover UPnP devices on the network."""
        devices = []

        try:
            import upnpclient

            logger.info("Scanning for UPnP devices")

            # Discover UPnP devices
            loop = asyncio.get_running_loop()
            discovered = await loop.run_in_executor(
                None,
                lambda: upnpclient.discover(timeout=self._settings.upnp_timeout),
            )

            for device in discovered:
                try:
                    device_info = DeviceInfo(
                        name=device.friendly_name or "Unknown",
                        ip_address=device.location.split("//")[1].split(":")[0]
                        if device.location
                        else "unknown",
                        device_type=device.device_type or "unknown",
                        manufacturer=getattr(device, "manufacturer", None),
                        model=getattr(device, "model_name", None),
                        services=[s.name for s in device.services],
                        controllable=len(device.services) > 0,
                    )
                    devices.append(device_info)
                    self._discovered_devices[device_info.ip_address] = device_info
                except Exception as e:
                    logger.warning("Error processing UPnP device", error=str(e))

        except ImportError:
            logger.warning("upnpclient not available")
        except Exception as e:
            logger.error("UPnP discovery failed", error=str(e))

        return devices

    async def discover_ssdp_devices(self) -> list[DeviceInfo]:
        """Discover devices using SSDP (Simple Service Discovery Protocol)."""
        devices = []

        try:
            from ssdpy import SSDPClient

            logger.info("Scanning for SSDP devices")

            client = SSDPClient()
            responses = client.m_search("ssdp:all", mx=2)

            for response in responses:
                try:
                    location = response.get("location", "")
                    ip_address = location.split("//")[1].split(":")[0] if "//" in location else ""

                    if ip_address and ip_address not in self._discovered_devices:
                        device_info = DeviceInfo(
                            name=response.get("server", "Unknown SSDP Device"),
                            ip_address=ip_address,
                            device_type=response.get("st", "unknown"),
                            services=[],
                            controllable=False,
                        )
                        devices.append(device_info)
                        self._discovered_devices[ip_address] = device_info
                except Exception as e:
                    logger.warning("Error processing SSDP response", error=str(e))

        except ImportError:
            logger.warning("ssdpy not available")
        except Exception as e:
            logger.error("SSDP discovery failed", error=str(e))

        return devices

    async def discover_mdns_devices(self) -> list[DeviceInfo]:
        """Discover devices using mDNS/Zeroconf."""
        devices = []

        try:
            from zeroconf import Zeroconf, ServiceBrowser
            import time

            logger.info("Scanning for mDNS devices")

            class DeviceListener:
                def __init__(self):
                    self.devices = []

                def add_service(self, zc, service_type, name):
                    info = zc.get_service_info(service_type, name)
                    if info:
                        ip = socket.inet_ntoa(info.addresses[0]) if info.addresses else ""
                        if ip:
                            self.devices.append(
                                DeviceInfo(
                                    name=name.replace(f".{service_type}", ""),
                                    ip_address=ip,
                                    device_type=service_type,
                                    services=[service_type],
                                    controllable=True,
                                )
                            )

                def remove_service(self, zc, service_type, name):
                    pass

                def update_service(self, zc, service_type, name):
                    pass

            zeroconf = Zeroconf()
            listener = DeviceListener()

            # Browse common service types
            service_types = [
                "_http._tcp.local.",
                "_hap._tcp.local.",  # HomeKit
                "_googlecast._tcp.local.",  # Chromecast
                "_airplay._tcp.local.",  # AirPlay
                "_raop._tcp.local.",  # AirPlay audio
                "_smarttv._tcp.local.",  # Smart TVs
            ]

            browsers = []
            for service_type in service_types:
                try:
                    browser = ServiceBrowser(zeroconf, service_type, listener)
                    browsers.append(browser)
                except Exception:
                    pass

            # Wait for discovery
            await asyncio.sleep(self._settings.network_scan_timeout)

            zeroconf.close()

            for device in listener.devices:
                if device.ip_address not in self._discovered_devices:
                    devices.append(device)
                    self._discovered_devices[device.ip_address] = device

        except ImportError:
            logger.warning("zeroconf not available")
        except Exception as e:
            logger.error("mDNS discovery failed", error=str(e))

        return devices

    async def discover_all(self) -> list[DeviceInfo]:
        """Discover all devices on the network using multiple protocols."""
        logger.info("Starting full network discovery")

        # Run all discovery methods concurrently
        results = await asyncio.gather(
            self.discover_upnp_devices(),
            self.discover_ssdp_devices(),
            self.discover_mdns_devices(),
            return_exceptions=True,
        )

        # Combine results
        all_devices = []
        for result in results:
            if isinstance(result, list):
                all_devices.extend(result)
            elif isinstance(result, Exception):
                logger.error("Discovery method failed", error=str(result))

        # Deduplicate by IP
        unique_devices = {}
        for device in all_devices:
            if device.ip_address not in unique_devices:
                unique_devices[device.ip_address] = device
            else:
                # Merge information
                existing = unique_devices[device.ip_address]
                existing.services.extend(device.services)
                existing.services = list(set(existing.services))
                if not existing.controllable and device.controllable:
                    existing.controllable = device.controllable

        devices = list(unique_devices.values())
        logger.info("Network discovery complete", device_count=len(devices))

        return devices

    def get_discovered_devices(self) -> list[DeviceInfo]:
        """Get the list of previously discovered devices."""
        return list(self._discovered_devices.values())

    async def control_device(
        self,
        device_ip: str,
        action: str,
        parameters: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        """
        Send a control command to a device.

        Args:
            device_ip: IP address of the device
            action: Action to perform (e.g., 'power_on', 'power_off', 'volume_up')
            parameters: Additional parameters for the action

        Returns:
            Result of the action
        """
        parameters = parameters or {}

        if device_ip not in self._discovered_devices:
            return {"success": False, "error": "Device not found"}

        device = self._discovered_devices[device_ip]
        logger.info("Controlling device", device=device.name, action=action)

        # Try UPnP control
        result = await self._control_upnp(device_ip, action, parameters)
        if result.get("success"):
            return result

        # Try HTTP-based control (for smart devices)
        result = await self._control_http(device_ip, action, parameters)
        if result.get("success"):
            return result

        return {"success": False, "error": "No compatible control method found"}

    async def _control_upnp(
        self,
        device_ip: str,
        action: str,
        parameters: dict[str, Any],
    ) -> dict[str, Any]:
        """Control device via UPnP."""
        try:
            import upnpclient

            # Find the device
            loop = asyncio.get_running_loop()
            devices = await loop.run_in_executor(
                None,
                lambda: upnpclient.discover(timeout=2),
            )

            target_device = None
            for device in devices:
                if device_ip in (device.location or ""):
                    target_device = device
                    break

            if not target_device:
                return {"success": False, "error": "Device not found via UPnP"}

            # Map actions to UPnP service calls
            action_map = {
                "power_on": ("AVTransport", "Play", {"InstanceID": 0, "Speed": "1"}),
                "power_off": ("AVTransport", "Stop", {"InstanceID": 0}),
                "pause": ("AVTransport", "Pause", {"InstanceID": 0}),
                "volume_up": ("RenderingControl", "SetVolume", {"InstanceID": 0, "Channel": "Master", "DesiredVolume": "+5"}),
                "volume_down": ("RenderingControl", "SetVolume", {"InstanceID": 0, "Channel": "Master", "DesiredVolume": "-5"}),
                "mute": ("RenderingControl", "SetMute", {"InstanceID": 0, "Channel": "Master", "DesiredMute": True}),
                "unmute": ("RenderingControl", "SetMute", {"InstanceID": 0, "Channel": "Master", "DesiredMute": False}),
            }

            if action not in action_map:
                return {"success": False, "error": f"Unknown action: {action}"}

            service_name, method_name, default_params = action_map[action]

            # Find the service
            target_service = None
            for service in target_device.services:
                if service_name in service.name:
                    target_service = service
                    break

            if not target_service:
                return {"success": False, "error": f"Service {service_name} not found"}

            # Call the method
            method = getattr(target_service, method_name, None)
            if method:
                params = {**default_params, **parameters}
                await loop.run_in_executor(None, lambda: method(**params))
                return {"success": True, "action": action, "device": device_ip}

        except Exception as e:
            logger.error("UPnP control failed", error=str(e))

        return {"success": False, "error": "UPnP control failed"}

    async def _control_http(
        self,
        device_ip: str,
        action: str,
        parameters: dict[str, Any],
    ) -> dict[str, Any]:
        """Control device via HTTP API."""
        import httpx

        # Common HTTP endpoints for smart devices
        endpoints = {
            "power_on": [
                ("POST", f"http://{device_ip}:8008/apps/YouTube", {}),  # Chromecast
                ("POST", f"http://{device_ip}/api/power", {"state": "on"}),
                ("GET", f"http://{device_ip}/power/on", {}),
            ],
            "power_off": [
                ("POST", f"http://{device_ip}/api/power", {"state": "off"}),
                ("GET", f"http://{device_ip}/power/off", {}),
            ],
        }

        if action not in endpoints:
            return {"success": False, "error": f"Unknown HTTP action: {action}"}

        async with httpx.AsyncClient(timeout=5.0) as client:
            for method, url, payload in endpoints[action]:
                try:
                    if method == "POST":
                        response = await client.post(url, json=payload)
                    else:
                        response = await client.get(url)

                    if response.status_code in (200, 201, 204):
                        return {"success": True, "action": action, "device": device_ip}
                except Exception:
                    continue

        return {"success": False, "error": "HTTP control failed"}


# Global instance
_network_tool = NetworkDeviceTool()


@tool
async def discover_devices_tool() -> str:
    """
    Discover all devices on the local network.

    This will scan for devices using UPnP, SSDP, and mDNS protocols
    to find smart TVs, speakers, and other controllable devices.

    Returns:
        A formatted list of discovered devices with their capabilities.
    """
    devices = await _network_tool.discover_all()

    if not devices:
        return "No devices found on the network."

    result = f"Found {len(devices)} device(s) on the network:\n\n"
    for device in devices:
        result += f"- **{device.name}**\n"
        result += f"  IP: {device.ip_address}\n"
        result += f"  Type: {device.device_type}\n"
        if device.manufacturer:
            result += f"  Manufacturer: {device.manufacturer}\n"
        if device.services:
            result += f"  Services: {', '.join(device.services[:5])}\n"
        result += f"  Controllable: {'Yes' if device.controllable else 'No'}\n\n"

    return result


@tool
async def control_device_tool(
    device_ip: str,
    action: str,
    parameters: str = "",
) -> str:
    """
    Control a network device.

    Args:
        device_ip: The IP address of the device to control
        action: The action to perform. Available actions:
                - power_on: Turn on the device
                - power_off: Turn off the device
                - pause: Pause playback
                - volume_up: Increase volume
                - volume_down: Decrease volume
                - mute: Mute the device
                - unmute: Unmute the device
        parameters: Optional JSON string of additional parameters

    Returns:
        Result of the control action.
    """
    import json

    params = {}
    if parameters:
        try:
            params = json.loads(parameters)
        except json.JSONDecodeError:
            return f"Invalid parameters JSON: {parameters}"

    result = await _network_tool.control_device(device_ip, action, params)

    if result.get("success"):
        return f"Successfully performed '{action}' on device {device_ip}"
    else:
        return f"Failed to perform '{action}': {result.get('error', 'Unknown error')}"

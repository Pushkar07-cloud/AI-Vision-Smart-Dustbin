"""
Network Discovery Utility
Automatically detects IP Webcam and ESP32 devices on local Wi-Fi subnet.
"""

import socket
import logging
import requests
from concurrent.futures import ThreadPoolExecutor
from typing import Tuple, Optional, List

logger = logging.getLogger(__name__)


def get_local_ip() -> str:
    """Get primary local IP of the host machine."""
    try:
        s = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        s.connect(("8.8.8.8", 80))
        local_ip = s.getsockname()[0]
        s.close()
        return local_ip
    except Exception:
        return "127.0.0.1"


def scan_devices_on_subnet(subnet_prefix: Optional[str] = None, timeout: float = 0.15) -> Tuple[Optional[str], Optional[str]]:
    """
    Scan subnet for IP Webcam (port 8080) and ESP32 (port 80).
    
    Returns:
        (cam_ip, esp_ip) tuple
    """
    if not subnet_prefix:
        local_ip = get_local_ip()
        parts = local_ip.split(".")
        if len(parts) == 4 and parts[0] != "127":
            subnet_prefix = f"{parts[0]}.{parts[1]}.{parts[2]}"
        else:
            subnet_prefix = "192.168.1"
    
    discovered_cam = None
    discovered_esp = None

    def check_host(host_num: int):
        ip = f"{subnet_prefix}.{host_num}"
        # Test port 8080 (IP Webcam)
        try:
            s = socket.socket()
            s.settimeout(timeout)
            s.connect((ip, 8080))
            s.close()
            return ("CAM", ip)
        except Exception:
            pass
        
        # Test port 80 (ESP32)
        try:
            s = socket.socket()
            s.settimeout(timeout)
            s.connect((ip, 80))
            s.close()
            return ("ESP", ip)
        except Exception:
            pass
        
        return None

    with ThreadPoolExecutor(max_workers=60) as executor:
        results = executor.map(check_host, range(1, 255))
        for res in results:
            if res:
                tag, ip = res
                if tag == "CAM" and not discovered_cam:
                    # Validate IP Webcam server header
                    try:
                        r = requests.get(f"http://{ip}:8080/", timeout=0.5)
                        if "IP Webcam" in r.headers.get("Server", "") or r.status_code == 200:
                            discovered_cam = ip
                    except Exception:
                        discovered_cam = ip
                elif tag == "ESP" and not discovered_esp:
                    # Validate ESP32 /status endpoint
                    try:
                        r = requests.get(f"http://{ip}/status", timeout=0.5)
                        if "ONLINE" in r.text or "pos" in r.text:
                            discovered_esp = ip
                    except Exception:
                        discovered_esp = ip

    return discovered_cam, discovered_esp


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    print("Local IP:", get_local_ip())
    cam, esp = scan_devices_on_subnet()
    print("Detected Camera:", cam)
    print("Detected ESP32:", esp)

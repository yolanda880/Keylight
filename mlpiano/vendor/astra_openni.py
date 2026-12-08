"""Device ABI of the bundled Orbbec OpenNI 2.3.0.86 beta6 Windows runtime."""
import ctypes
from openni import openni2


class DeviceInfo(ctypes.Structure):
    # Orbbec's OniCTypes.h adds serialNumber before the USB IDs. PyPI openni
    # describes the upstream three-string struct. Passing its smaller output
    # buffer to this DLL corrupts the process heap during device open.
    _fields_ = [(name, ctypes.c_char*256) for name in ("uri","vendor","name","serialNumber")] + [
        ("usbVendorId",ctypes.c_uint16),("usbProductId",ctypes.c_uint16)]


class AstraDevice(openni2.Device):
    @classmethod
    def enumerate_uris(cls):
        api = openni2.c_api
        pointer = ctypes.POINTER(api.OniDeviceInfo)()
        count = ctypes.c_int()
        api.oniGetDeviceList(ctypes.byref(pointer),ctypes.byref(count))
        try:
            entries = ctypes.cast(pointer,ctypes.POINTER(DeviceInfo))
            return [entries[i].uri for i in range(count.value)]
        finally:
            api.oniReleaseDeviceList(pointer)

    def get_device_info(self):
        if self._devinfo is None:
            api = openni2.c_api
            info = DeviceInfo()
            api.oniDeviceGetInfo(self._handle,ctypes.cast(ctypes.byref(info),ctypes.POINTER(api.OniDeviceInfo)))
            self._devinfo = info
            self.uri = info.uri
        return self._devinfo

    device_info = property(get_device_info)


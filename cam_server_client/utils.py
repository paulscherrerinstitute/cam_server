from urllib.parse import urlparse

def get_host_port_from_stream_address(stream_address):
    if not '//' in stream_address:
        #For urlparse if there is no protocol
        stream_address = "//" + stream_address

    if stream_address.startswith("ipc"):
        return stream_address.split("//")[1], -1

    parsed = urlparse(stream_address)
    host = parsed.hostname
    port = parsed.port
    return host, port

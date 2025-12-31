import pyopencl as cl

# Get platform and device information
platforms = cl.get_platforms()
devices = platforms[0].get_devices()

# Create a context with the first device
context = cl.Context([devices[0]])

# Create a command queue
queue = cl.CommandQueue(context)

print("Platform:", platforms[0].name)

print("Device:", devices[0].name)

print("Platform:", platforms[1].name)
devices = platforms[1].get_devices()
print("all platforms: ",devices[0].name)


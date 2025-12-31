import pyopencl as cl

class DeviceBuffer():
    m_cl_ctx = None
    m_data = None
    m_size = 0
    m_owns_data = False

    def __init__(self,context):
        self.m_cl_ctx = context

    def size(self):
        return self.m_size

    def allocate(self,n):
        if (self.m_data and self.m_size>=n):
            return

        self.destroy()
        self.m_data = cl.Buffer(self.m_cl_ctx,flags=cl.mem_flags.READ_WRITE, size=4*n) # 4 bytes per value
        return 

    def destroy(self):
        if (self.m_data and self.m_owns_data):
            self.m_data.release()
            
        self.m_data = None
        self.m_size = 0

        return
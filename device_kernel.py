import pyopencl as cl

class DeviceProgram():
    m_cl_program = None
    kernel = None
    def __init__(self, context, device, kernel_str):
        self.device = device
        self.kernel_str = kernel_str
        
        if (self.m_cl_program!=None):
            # release program

            self.m_cl_program = None
        
        kernel_src_lenght = len(kernel_str)
        self.m_cl_program = cl.Program(context,kernel_str).build() #options=["-cl-opt-disable"]
        log = self.m_cl_program.get_build_info(context.devices[0], cl.program_build_info.LOG)


        return

    def getKernel(self,name):

        self.kernel = cl.Kernel(self.m_cl_program,name)

        return self.kernel

        
        



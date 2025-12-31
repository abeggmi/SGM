import numpy as np
import re
from device_kernel import DeviceProgram
import pyopencl as cl
from device_buffer import DeviceBuffer
import time
import pathlib

DP_BLOCK_SIZE = np.uint8(16)
WARP_SIZE = 32
BLOCK_SIZE = WARP_SIZE * np.uint8(8)
DP_BLOCKS_PER_THREAD = 1
MAX_NUM_PATHS = 4

class PathAggregationNew:

    # m_streams = []
    # m_sub_buffers = []
    # dest = None

    def __init__(self,max_disparity, context, device,queue, height,width, NUM_PATHS):
        self.height = height
        self.width = width
        self.m_cost_buffer = DeviceBuffer(context)
        self.max_disparity = max_disparity
        self.context = context
        self.device = device
        self.num_paths = NUM_PATHS

        self.m_down2up = VerticalPathAggregationNew(-1,max_disparity, context,device)
        self.m_up2down = VerticalPathAggregationNew(1, max_disparity, context, device)
        self.m_right2left = HorizontalPathAggregationNew(-1, max_disparity, context, device)
        self.m_left2right = HorizontalPathAggregationNew(1, max_disparity, context, device)

        if (NUM_PATHS==8):
            self.m_upleft2downright = ObliquePathAggregation(1,1,max_disparity,self.context, self.device);
            self.m_downright2upleft = ObliquePathAggregation(-1,-1,max_disparity,self.context, self.device);
            self.m_upright2downleft = ObliquePathAggregation(-1,1,max_disparity,self.context, self.device);
            self.m_downleft2upright = ObliquePathAggregation(1,-1,max_disparity,self.context, self.device);
        
        self.queue = queue
        self.dest = np.zeros((height*width*self.max_disparity), dtype=np.uint8);
        self.m_sub_buffers=[]
        for i in range(NUM_PATHS):
            self.m_sub_buffers.append(cl.Buffer(self.context, flags=cl.mem_flags.READ_WRITE, size =self.dest.nbytes ))


        return

    def enqueue(self,cost_buffer,width,height,p1,p2, min_disp, max_disp):

    
         # enqueue kernels
        start_t = time.time()
        self.m_down2up.enqueue(self.m_sub_buffers[0],cost_buffer, width, height, p1, p2,max_disp, self.queue)
        self.m_up2down.enqueue(self.m_sub_buffers[1],cost_buffer, width, height, p1, p2, max_disp, self.queue)
        self.m_right2left.enqueue(self.m_sub_buffers[2],cost_buffer, width, height, p1, p2,max_disp, self.queue)
        self.m_left2right.enqueue(self.m_sub_buffers[3],cost_buffer, width, height, p1, p2, max_disp, self.queue)

        if (self.num_paths==8):
            self.m_upleft2downright.enqueue(self.m_sub_buffers[4],cost_buffer, width, height, p1, p2,max_disp,self.queue)
            self.m_downright2upleft.enqueue(self.m_sub_buffers[5],cost_buffer, width, height, p1, p2, max_disp, self.queue)
            self.m_upright2downleft.enqueue(self.m_sub_buffers[6],cost_buffer, width, height, p1, p2,max_disp, self.queue)
            self.m_downleft2upright.enqueue(self.m_sub_buffers[7],cost_buffer, width, height, p1, p2, max_disp, self.queue)

        end_t = time.time()

        # print("time elapsed: ", end_t-start_t)


        return self.m_sub_buffers
    
    def release_buffers(self):

        for i in range(self.num_paths):
            self.m_sub_buffers[i].release()
        


class VerticalPathAggregationNew():
   
    m_program = None
    m_kernel = None

    def __init__(self,direction,max_disparity, context, device):
        #init parameters
        self.direction = direction
        self.max_disparity = max_disparity
        self.context = context
        self.device = device

        # set script path
        self.sp = str(pathlib.Path(__file__).parent.resolve())

        # load the kernel source
        kernel_inittype  = open(self.sp + "/ocl/sgm/inttypes.cl").read()
        kernel_utility = open(self.sp + "/ocl/sgm/utility.cl").read()
        kernel_path_aggregation_common = open(self.sp + "/ocl/sgm/path_aggregation_common.cl").read()
        kernel_path_aggregation_vertical = open(self.sp + "/ocl/sgm/path_aggregation_vertical.cl").read()

        # concatenate kernel source
        kernel_src = kernel_inittype+kernel_utility+kernel_path_aggregation_common+kernel_path_aggregation_vertical

        # replace defines in source codes with defined values
        kernel_max_disparity = "#define MAX_DISPARITY "+str(self.max_disparity) + "\n"
        kernel_direction = "#define DIRECTION "+str(self.direction) + "\n"
        kernel_DP_BLOCKS_PER_THREAD = "#define DP_BLOCKS_PER_THREAD "+str(DP_BLOCKS_PER_THREAD) + "\n"

        kernel_src=re.sub("@MAX_DISPARITY@",kernel_max_disparity, kernel_src)
        kernel_src=re.sub("@DIRECTION@",kernel_direction, kernel_src)
        kernel_src=re.sub("@DP_BLOCKS_PER_THREAD@",kernel_DP_BLOCKS_PER_THREAD, kernel_src)

        SUBGROUP_SIZE = np.uint8(self.max_disparity/DP_BLOCK_SIZE)
        # print(SUBGROUP_SIZE)

        kernel_DP_BLOCK_SIZE = "#define DP_BLOCK_SIZE "+str(DP_BLOCK_SIZE) + "\n"
        kernel_SUBGROUP_SIZE = "#define SUBGROUP_SIZE "+str(SUBGROUP_SIZE) + "\n"
        kernel_BLOCK_SIZE = "#define BLOCK_SIZE "+str(BLOCK_SIZE) + "\n"
        kernel_SIZE = "#define SIZE "+str(SUBGROUP_SIZE) + "\n"
        

        kernel_src=re.sub("@DP_BLOCK_SIZE@", kernel_DP_BLOCK_SIZE, kernel_src)
        kernel_src=re.sub("@SUBGROUP_SIZE@",kernel_SUBGROUP_SIZE, kernel_src)
        kernel_src=re.sub("@BLOCK_SIZE@",kernel_BLOCK_SIZE, kernel_src)
        kernel_src=re.sub("@SIZE@",kernel_SIZE, kernel_src)

        # print(kernel_src)
        # create program and  get kernel
        self.m_program = DeviceProgram(context, device, kernel_src)
        self.m_kernel = self.m_program.getKernel( 'aggregate_vertical_path_kernel')

    def get_kernel(self):
        return self.m_kernel

    def enqueue(self,dest_buffer, cost_buffer, width , height, p1, p2, max_disp,queue):

        self.m_kernel.set_arg(0,dest_buffer)
        self.m_kernel.set_arg(1,cost_buffer)
        self.m_kernel.set_arg(2,width)
        self.m_kernel.set_arg(3,height)
        self.m_kernel.set_arg(4,p1)
        self.m_kernel.set_arg(5,p2)
        self.m_kernel.set_arg(6,np.int32(0))

        nr_of_subgroups = np.int32(max_disp/16);
        # print(nr_of_subgroups)
        paths_per_block = np.int32(256/nr_of_subgroups)
        # print(paths_per_block)
        global_size = np.int32((width+paths_per_block-1)/paths_per_block)*256;
        # print(global_size)
        local_size = BLOCK_SIZE
        # print(local_size)

        # global_size = 3840
        # local_size = 256;
        cl.enqueue_nd_range_kernel(queue, self.m_kernel, global_work_size = (global_size,), local_work_size =(local_size,)).wait()
        
        return 

class HorizontalPathAggregationNew():

    def __init__(self,direction,max_disparity, context, device):
        self.direction = direction
        self.max_disparity = max_disparity
        self.context = context
        self.device = device

        # set script path
        self.sp = str(pathlib.Path(__file__).parent.resolve())

        # load the kernel source
        kernel_inittype  = open(self.sp + "/ocl/sgm/inttypes.cl").read()
        kernel_utility = open(self.sp + "/ocl/sgm/utility.cl").read()
        kernel_path_aggregation_common = open(self.sp + "/ocl/sgm/path_aggregation_common.cl").read()
        kernel_path_aggregation_vertical = open(self.sp + "/ocl/sgm/path_aggregation_horizontal.cl").read()

            # concatenate kernel source
        kernel_src = kernel_inittype+kernel_utility+kernel_path_aggregation_common+kernel_path_aggregation_vertical

        # replace defines in source codes with defined values
        kernel_max_disparity = "#define MAX_DISPARITY "+str(self.max_disparity) + "\n"
        kernel_direction = "#define DIRECTION "+str(self.direction) + "\n"
        kernel_DP_BLOCKS_PER_THREAD = "#define DP_BLOCKS_PER_THREAD "+str(DP_BLOCKS_PER_THREAD) + "\n"

        kernel_src=re.sub("@MAX_DISPARITY@",kernel_max_disparity, kernel_src)
        kernel_src=re.sub("@DIRECTION@",kernel_direction, kernel_src)
        #kernel_src=re.sub("@DP_BLOCKS_PER_THREAD@",kernel_DP_BLOCKS_PER_THREAD, kernel_src)

        SUBGROUP_SIZE = np.uint8(self.max_disparity/DP_BLOCK_SIZE)

        kernel_DP_BLOCK_SIZE = "#define DP_BLOCK_SIZE "+str(DP_BLOCK_SIZE) + "\n"
        kernel_SUBGROUP_SIZE = "#define SUBGROUP_SIZE "+str(SUBGROUP_SIZE) + "\n"
        kernel_BLOCK_SIZE = "#define BLOCK_SIZE "+str(BLOCK_SIZE) + "\n"
        kernel_SIZE = "#define SIZE "+str(SUBGROUP_SIZE) + "\n"
        

        kernel_src=re.sub("@DP_BLOCK_SIZE@", kernel_DP_BLOCK_SIZE, kernel_src)
        kernel_src=re.sub("@SUBGROUP_SIZE@",kernel_SUBGROUP_SIZE, kernel_src)
        kernel_src=re.sub("@BLOCK_SIZE@",kernel_BLOCK_SIZE, kernel_src)
        kernel_src=re.sub("@SIZE@",kernel_SIZE, kernel_src)

        # print(kernel_src)
        # create program and  get kernel
        self.m_program = DeviceProgram(context, device, kernel_src)
        self.m_kernel = self.m_program.getKernel('aggregate_horizontal_path_kernel')

    def get_kernel(self):
        return self.m_kernel

    def enqueue(self,dest_buffer, cost_buffer, width , height, p1, p2, max_disp,queue):

        self.m_kernel.set_arg(0,dest_buffer)
        self.m_kernel.set_arg(1,cost_buffer)
        self.m_kernel.set_arg(2,width)
        self.m_kernel.set_arg(3,height)
        self.m_kernel.set_arg(4,p1)
        self.m_kernel.set_arg(5,p2)
        self.m_kernel.set_arg(6,np.int32(0))

        nr_of_subgroups = np.int32(max_disp/16);
        # print(nr_of_subgroups)
        paths_per_block = np.int32(256/nr_of_subgroups)
        # print(paths_per_block)
        global_size = np.int32((height+paths_per_block-1)/paths_per_block)*256;
        local_size = BLOCK_SIZE
        # print(global_size)
        # print(local_size)
        # global_size = 3840;
        # local_size = 256;
        cl.enqueue_nd_range_kernel(queue, self.m_kernel, global_work_size = (global_size,), local_work_size =(local_size,)).wait()
        
        return 
    
class ObliquePathAggregation():

   
    m_program = None
    m_kernel = None


    def __init__(self,x_direction,y_direction,max_disparity,context, device):
        #init parameters
        self.x_direction = x_direction
        self.y_direction = y_direction
        self.max_disparity = max_disparity
        self.context = context
        self.device = device

        # set script path
        self.sp = str(pathlib.Path(__file__).parent.resolve())
 

        # load the kernel source
        kernel_inittype  = open(self.sp + "/ocl/sgm/inttypes.cl").read()
        kernel_utility = open(self.sp + "/ocl/sgm/utility.cl").read()
        kernel_path_aggregation_common = open(self.sp + "/ocl/sgm/path_aggregation_common.cl").read()
        kernel_path_aggregation_oblique = open(self.sp + "/ocl/sgm/path_aggregation_oblique.cl").read()

        # concatenate kernel source
        kernel_src = kernel_inittype+kernel_utility+kernel_path_aggregation_common+kernel_path_aggregation_oblique

        # replace defines in source codes with defined values
        kernel_max_disparity = "#define MAX_DISPARITY "+str(self.max_disparity) + "\n"
        kernel_x_direction = "#define X_DIRECTION "+str(self.x_direction) + "\n"
        kernel_y_direction = "#define Y_DIRECTION "+str(self.y_direction) + "\n"
        # kernel_DP_BLOCKS_PER_THREAD = "#define DP_BLOCKS_PER_THREAD "+str(DP_BLOCKS_PER_THREAD) + "\n"

        kernel_src=re.sub("@MAX_DISPARITY@",kernel_max_disparity, kernel_src)
        kernel_src=re.sub("@X_DIRECTION@",kernel_x_direction, kernel_src)
        kernel_src=re.sub("@Y_DIRECTION@",kernel_y_direction, kernel_src)

        # kernel_src=re.sub("@DP_BLOCKS_PER_THREAD@",kernel_DP_BLOCKS_PER_THREAD, kernel_src)

        SUBGROUP_SIZE = np.uint8(self.max_disparity/DP_BLOCK_SIZE)

        kernel_DP_BLOCK_SIZE = "#define DP_BLOCK_SIZE "+str(DP_BLOCK_SIZE) + "\n"
        kernel_SUBGROUP_SIZE = "#define SUBGROUP_SIZE "+str(SUBGROUP_SIZE) + "\n"
        kernel_BLOCK_SIZE = "#define BLOCK_SIZE "+str(BLOCK_SIZE) + "\n"
        kernel_SIZE = "#define SIZE "+str(SUBGROUP_SIZE) + "\n"
        

        kernel_src=re.sub("@DP_BLOCK_SIZE@", kernel_DP_BLOCK_SIZE, kernel_src)
        kernel_src=re.sub("@SUBGROUP_SIZE@",kernel_SUBGROUP_SIZE, kernel_src)
        kernel_src=re.sub("@BLOCK_SIZE@",kernel_BLOCK_SIZE, kernel_src)
        kernel_src=re.sub("@SIZE@",kernel_SIZE, kernel_src)

        # print(kernel_src)
        # create program and  get kernel
        self.m_program = DeviceProgram(context, device, kernel_src)
        self.m_kernel = self.m_program.getKernel( 'aggregate_oblique_path_kernel')



    def get_kernel(self):
        return self.m_kernel

    def enqueue(self,dest_buffer, cost_buffer, width , height, p1, p2, max_disp,queue):

        self.m_kernel.set_arg(0,dest_buffer)
        self.m_kernel.set_arg(1,cost_buffer)
        self.m_kernel.set_arg(2,np.int32(width))
        self.m_kernel.set_arg(3,np.int32(height))
        self.m_kernel.set_arg(4,np.uint32(p1))
        self.m_kernel.set_arg(5,np.uint32(p2))
        self.m_kernel.set_arg(6,np.int32(0))

        WARP_SIZE = 32;
        BLOCK_SIZE = WARP_SIZE *8;
        DP_BLOCK_SIZE = 16;

        SUBGROUP_SIZE = max_disp/DP_BLOCK_SIZE;
        PATHS_PER_BLOCK = BLOCK_SIZE/SUBGROUP_SIZE;

        gdim = np.int32((np.int32(width) + np.int32(height) + np.int32(PATHS_PER_BLOCK) - 2)) // np.int32(PATHS_PER_BLOCK);
        bdim = BLOCK_SIZE;

        global_size = gdim*BLOCK_SIZE
        local_size = bdim
        # print(global_size)
        # print(local_size)
        
        cl.enqueue_nd_range_kernel(queue, self.m_kernel, global_work_size = (global_size,), local_work_size =(local_size,)).wait()

        return 

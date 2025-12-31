#define uint32_t uint
#define SUBPIXEL_SHIFT 4
#define DIVISOR 16
__kernel void calc_depth_from_disp(
    global uint32_t* disp_in, 
    global float* depth_out, 
    float focal_length, 
    float baseline)
{

    const int gid = get_global_id(0);

    float disp = ((float)disp_in[gid])/16;

    if (disp>0){
        depth_out[gid] = focal_length*baseline/disp;
    }else{
        depth_out[gid]=0.0;
    }

}
   


#define uint8_t uchar
#define uint32_t uint
#define uint16_t ushort
#define SUBPIXEL_SHIFT 4

kernel void consistency_check_depth(
    global uint32_t* left_disp,
    global uint32_t* right_disp,
    global float* left_depth,
    global float* right_depth,
    global float* left_cons, 
    global float* right_cons,
    int width,
    int height
){

    const int x = get_global_id(0)%width;
    const int y = get_global_id(0)/width;

    // left to right consistency

    uint16_t disp = (uint16_t)left_disp[x+y*width]>>SUBPIXEL_SHIFT;
    float depth_left = left_depth[x+y*width];
    float depth_right=0;
    

    if (true){
        if (x-disp>=0){
            depth_right = right_depth[x-disp+y*width];
            // left_cons[0]=(float)disp;
            // left_cons[1]=left_depth[x+y*width];
            // left_cons[2]=depth_right;
            // left_cons[3]=fabs(depth_left-depth_right);
            left_cons[x+y*width]=fabs(depth_left-depth_right);
        }else{
            left_cons[x+y*width]=255.0; 
        }
    }

    


    // // right to left consistency
    disp = (uint16_t)right_disp[x+y*width]>>SUBPIXEL_SHIFT;
    depth_right = right_depth[x+y*width];

    if (x+disp<width){
        depth_left = left_depth[x+disp+y*width];
        right_cons[x+y*width]=fabs(depth_right-depth_left);
    }else{
        right_cons[x+y*width]=255; 
    }

}
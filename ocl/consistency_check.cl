#define uint8_t uchar
#define uint32_t uint
#define uint16_t ushort
#define SUBPIXEL_SHIFT 4

kernel void consistency_check(
    global uint32_t* left_disp,
    global uint32_t* right_disp,
    global uint16_t* left_cons,
    global uint16_t* right_cons,
    int width,
    int height
){

    const int x = get_global_id(0)%width;
    const int y = get_global_id(0)/width;

    // left to right consistency

    uint16_t disp = (uint16_t)left_disp[x+y*width]>>SUBPIXEL_SHIFT;
    uint16_t disp_cons=0;
    
    if (true){

        if (x-disp>=0){
            disp_cons = (uint16_t)right_disp[x-disp+y*width]>>SUBPIXEL_SHIFT;
            left_cons[x+y*width]=abs(disp-disp_cons);
        }else{
            left_cons[x+y*width]=255; 
        }

    }
  
    
    // // right to left consistency
    disp = (uint16_t)right_disp[x+y*width]>>SUBPIXEL_SHIFT;
    disp_cons=0;

    if (x+disp<width){
        disp_cons = (uint16_t)left_disp[x+disp+y*width]>>SUBPIXEL_SHIFT;
        right_cons[x+y*width]=abs(disp-disp_cons);
    }else{
        right_cons[x+y*width]=255; 
    }

}
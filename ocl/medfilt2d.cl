#define uint8_t uchar
#define uint32_t uint
@KSIZE@
// #define KSIZE 5


void swap(uint *a, uint *b) {
	uint tmp;
	tmp = *b;
	*b = *a;
	*a = tmp;
}

kernel void medfilt2d(
    global uint32_t* img_in, 
    global uint32_t* img_out,  
    int width,
    int height,
    int ksize){

    const int x = get_global_id(0)%width;
    const int y = get_global_id(0)/width;

    uint32_t local_buffer[KSIZE*KSIZE];

    // // read correct values and sort them
    uint32_t index = 0;
    
    // read correct reagion to local buffer
    if (x>=KSIZE/2 && x+KSIZE/2<width && y>=KSIZE/2 && y+KSIZE/2<height){
        for (int j=-KSIZE/2;j<KSIZE/2+1;j++){
            for (int i = -KSIZE/2;i<KSIZE/2+1;i++){
                local_buffer[(i+KSIZE/2)+(j+KSIZE/2)*KSIZE]=img_in[x+i+(y+j)*width];
            }
        }

        //sort local buffer
        bool no_swap = false;
        while(!no_swap){
            no_swap=true;
            for (int i = 0; i<KSIZE*KSIZE-1;i++){
                if (local_buffer[i+1]<local_buffer[i]){
                    // swap elements
                    swap(&local_buffer[i+1], &local_buffer[i]);
                    no_swap=false;
                    
                }
            }
        }

        // select median filtered element --> KSIZE/2+1
        uint32_t med_value = local_buffer[KSIZE*KSIZE/2];

        // write median value to target
        img_out[x+y*width]=med_value;
    }else{
        img_out[x+y*width]=img_in[x+y*width];
    }
 

}
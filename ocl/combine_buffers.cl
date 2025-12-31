#define uint32_t uint
#define uint16_t ushort

kernel void combine_buffers(
    global const uint32_t*  first_buffer,
    global const uint32_t* second_buffer,
    global uint32_t* output_buffer,
    int shift_first,
    int shift_second
){

    int gid = get_global_id(0);
    uint16_t first_value = 0;
    uint16_t second_value = 0;
    
    if(shift_first<0){
        first_value = (uint16_t)first_buffer[gid]>>abs(shift_first);
    }else{
        first_value = (uint16_t)first_buffer[gid]<<shift_first;
    }

    if(shift_second<0){
        second_value = (uint16_t)second_buffer[gid]>>abs(shift_second);
    }else{
        second_value = (uint16_t)second_buffer[gid]<<shift_second;
    }


    output_buffer[gid]=(uint32_t)(first_value+second_value);


}
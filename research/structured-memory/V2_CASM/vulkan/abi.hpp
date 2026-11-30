#pragma once
#include <cstddef>
#include <cstdint>
#include <type_traits>
namespace casm_vk {
// No native pointers/STL. 64-bit epoch/byte offsets are split into explicit words.
struct alignas(16) BlockDesc {
 uint32_t epoch_lo,epoch_hi,object_id,frame_id;
 uint32_t block_id,generation,role,state;
 uint32_t byte_offset_lo,byte_offset_hi,capacity_lo,capacity_hi;
 uint32_t valid_tokens,row_stride_bytes,pin_count,reserved;
};
struct alignas(16) SelectionDesc {
 uint32_t epoch_lo,epoch_hi,block_id,generation;
 uint32_t layer,index_base_words,token_count,token_id_base_words;
};
struct Push {uint32_t src_base_words,dst_base_words,index_base_words,count,src_rows,dst_rows,age,id_base_words;};
static_assert(sizeof(BlockDesc)==64&&alignof(BlockDesc)==16,"block ABI");
static_assert(sizeof(SelectionDesc)==32&&alignof(SelectionDesc)==16,"selection ABI");
static_assert(sizeof(Push)==32&&offsetof(Push,id_base_words)==28,"push ABI");
static_assert(offsetof(BlockDesc,generation)==20&&offsetof(BlockDesc,byte_offset_lo)==32&&offsetof(BlockDesc,capacity_lo)==40&&offsetof(BlockDesc,valid_tokens)==48&&offsetof(BlockDesc,row_stride_bytes)==52,"block fields");
static_assert(offsetof(SelectionDesc,generation)==12&&offsetof(SelectionDesc,index_base_words)==20&&offsetof(SelectionDesc,token_count)==24&&offsetof(SelectionDesc,token_id_base_words)==28,"selection fields");
static_assert(std::is_trivially_copyable<BlockDesc>::value&&std::is_standard_layout<SelectionDesc>::value,"POD ABI");
}

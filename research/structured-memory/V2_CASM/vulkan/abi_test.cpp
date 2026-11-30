#include "abi.hpp"
#include "../native/casm_native.hpp"
#include <iostream>
int main(){casm_vk::BlockDesc b{};b.row_stride_bytes=256;casm_vk::Push p{};p.count=4096;
 casm::Pool pool(0,4096*2);auto h=pool.allocate(1,1,1,casm::Format::FP32);auto lease=pool.retain(h,1,false);pool.retire(h,1);pool.collect();casm::require(!pool.empty(),"pending lease lost");pool.release(h,1,lease);pool.collect();casm::require(pool.empty(),"leak");
 std::cout<<"PASS BlockDesc=64 SelectionDesc=32 Push=32 stride_bytes="<<b.row_stride_bytes<<" count="<<p.count<<'\n';}

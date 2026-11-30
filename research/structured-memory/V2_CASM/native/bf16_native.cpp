#include "casm_native.hpp"
#include <fstream>
int main(int argc,char** argv){if(argc!=3&&argc!=4)return 2;std::ifstream in(argv[1],std::ios::binary);std::ofstream out(argv[2],std::ios::binary);if(argc==4){uint16_t code;while(in.read(reinterpret_cast<char*>(&code),2)){auto b=casm::bits(casm::restore(code));out.write(reinterpret_cast<char*>(&b),4);}}else{uint32_t bits;while(in.read(reinterpret_cast<char*>(&bits),4)){auto code=casm::bf16(casm::from_bits(bits));out.write(reinterpret_cast<char*>(&code),2);}}return out?0:1;}

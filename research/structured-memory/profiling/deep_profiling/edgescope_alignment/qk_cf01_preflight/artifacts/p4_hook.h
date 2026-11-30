#pragma once
#include <command.h>
#include <pipeline.h>
#include <sstream>
#include <map>
struct P4Item {std::string name,bindings,constants;uint32_t q,lx,ly,lz,gx,gy,gz;uint64_t barriers;};
struct P4Capture {ncnn::VkCompute* target=nullptr;bool enabled=false;std::vector<P4Item> items;std::map<const ncnn::Pipeline*,std::string> names;};
extern thread_local P4Capture p4_capture;

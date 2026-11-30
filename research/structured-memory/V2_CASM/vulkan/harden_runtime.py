"""One-time preparation edit: constructor rollback for partial Vulkan resources."""
from pathlib import Path
p=Path(__file__).with_name('memory_probe.cpp');s=p.read_text()
assert 'struct OnFailure' not in s
s=s.replace('#include <memory>','#include <memory>\n#include <functional>')
s=s.replace('using namespace casm_vk;','using namespace casm_vk;\nstruct OnFailure {std::function<void()> action;bool active=true;~OnFailure(){if(active)action();}};')
s=s.replace('Context(){VkApplicationInfo','Context(){OnFailure rollback{[this]{cleanup();}};VkApplicationInfo')
s=s.replace('\n }\n ~Context(){','\n rollback.active=false;\n }\n void cleanup(){',1)
s=s.replace('\n};\nstruct Buffer','\n ~Context(){cleanup();}\n};\nstruct Buffer',1)
s=s.replace('4,bytes)){casm::require','4,bytes)){OnFailure rollback{[this]{cleanup();}};casm::require',1)
s=s.replace("<<flags<<'\\n';}","<<flags<<'\\n';rollback.active=false;}",1)
s=s.replace('~Buffer(){','void cleanup(){',1)
s=s.replace('\n void host_write','\n ~Buffer(){cleanup();}\n void host_write',1)
s=s.replace('buffers):c(ctx){std::array','buffers):c(ctx){OnFailure rollback{[this]{cleanup();}};pipes.reserve(3);std::array',1)
s=s.replace('pipes.push_back(p);}}','pipes.push_back(p);}rollback.active=false;}',1)
s=s.replace('~Pipelines(){','void cleanup(){',1)
s=s.replace('\n void dispatch','\n ~Pipelines(){cleanup();}\n void dispatch',1)
s=s.replace('if(!p.count)return;vkCmdBindPipeline','if(!p.count)return;casm::require(p.count<=c.prop.limits.maxComputeWorkGroupCount[0]&&c.prop.limits.maxComputeWorkGroupInvocations>=64&&c.prop.limits.maxComputeWorkGroupSize[0]>=64,"workgroup limits");vkCmdBindPipeline',1)
assert s.count('rollback.active=false')==3
p.write_text(s)

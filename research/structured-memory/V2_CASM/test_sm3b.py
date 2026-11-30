"""Adversarial lifecycle/allocator tests; simulated fences only."""
import unittest
import numpy as np
from core import *

FEATURE=np.arange(4096*64,dtype=np.float32).reshape(4096,64)
MASK=np.zeros((4,4096),bool)
for l in range(4):MASK[l,l::20]=True

def eligible(layout='E_gray'):
    m=EpochManager(layout=layout);m.insert(0,FEATURE)
    m.begin(1);m.insert(1,FEATURE)
    m.begin(2);m.freeze_masks(1,2,MASK)
    for t in range(3,8):m.begin(t)
    return m

class AllocatorTests(unittest.TestCase):
    def test_empty_full_reuse_stale(self):
        p=PagePool('x',8192);h=p.allocate(1,0,1,16);k=p.allocate(1,0,2,16)
        with self.assertRaises(CapacityError):p.allocate(1,0,3,1)
        p.rows(h)[:]=7;p.retire(h);p.collect();n=p.allocate(1,0,3,16)
        self.assertEqual(h.block,n.block);self.assertGreater(n.generation,h.generation)
        with self.assertRaises(StaleHandle):p.rows(h)
        with self.assertRaises(StaleHandle):p.resolve(n,2)
        p.retire(k);p.retire(n);p.collect();self.assertEqual(len(p.blocks),0)
    def test_fragmentation(self):
        p=PagePool('x',4*4096);hs=[p.allocate(1,0,i,16) for i in range(4)]
        for i in (0,2):p.retire(hs[i])
        p.collect();self.assertEqual(p.accounting()['external_fragmentation_bytes'],4096)
        with self.assertRaises(CapacityError):p.allocate(1,0,9,32)
        for i in (1,3):p.retire(hs[i])
        p.collect();self.assertEqual(p.accounting()['external_fragmentation_bytes'],0)
    def test_pin_retain_delay_duplicate_release(self):
        p=PagePool('x',4096);h=p.allocate(1,0,1,16);p.pin(h)
        with self.assertRaises(ContractError):p.retire(h)
        p.unpin(h);a=p.retain(h);p.retire(h);p.collect();self.assertEqual(len(p.blocks),1)
        p.release(h,a)
        with self.assertRaises(ContractError):p.release(h,a)
        p.collect();self.assertEqual(len(p.blocks),0)
    def test_zero_payload(self):
        p=PagePool('x',4096);h=p.allocate(1,0,1,0);self.assertEqual(p.rows(h).shape,(0,64))
        p.retire(h);p.collect();self.assertFalse(p.blocks)

class LifecycleTests(unittest.TestCase):
    def test_contract_and_early_recent_prompt(self):
        for bad in ({'objects':2},{'stride':2},{'reverse':True},{'memory_filter':True},{'frame_prune':True},{'prompts':2}):
            with self.assertRaises(ContractError):EpochManager(**bad)
        m=EpochManager();m.insert(0,FEATURE);m.begin(1);m.insert(1,FEATURE);m.begin(2);m.freeze_masks(1,2,MASK)
        with self.assertRaises(ContractError):m.compact(1)
        with self.assertRaises(ContractError):m.compact(0)
        self.assertTrue(np.array_equal(m.read(1)[0],FEATURE))
        for op in ('reverse','reprompt','history','change_smr_params'):
            with self.assertRaises(ContractError):m.unsupported(op)
    def test_migration_and_stale_selection(self):
        m=eligible();old=m.frames[1].handle;self.assertTrue(m.compact(1));self.assertFalse(m.compact(1))
        view=m.frames[1];self.assertNotEqual(view.handle,old)
        with self.assertRaises(StaleHandle):m.pools['dense'].resolve(old)
        for layer in range(4):
            for mode in ('strict','segment'):
                data,ids=m.read(1,layer,mode)
                self.assertEqual(set(ids),set(np.flatnonzero(MASK[layer])))
                self.assertTrue(np.array_equal(data,FEATURE[ids]))
        with self.assertRaises(StaleHandle):m.read(1,0,selection=object())
        with self.assertRaises(ContractError):m.read(1)
        builds=m.index_builds;m.read(1,0);m.read(1,0);self.assertEqual(m.index_builds,builds)
        m.begin(8);m.retire(1)
        with self.assertRaises(StaleHandle):m.read(1,0,selection=view.selection)
    def test_full_fence_and_deferred_old_snapshot(self):
        m=eligible();f=m.submit_read(1,full=True)
        with self.assertRaises(ContractError):m.compact(1)
        m.signal(f);s=m.submit_read(1);old=m.frames[1].handle;m.compact(1)
        self.assertEqual(m.pools['dense'].resolve(old,retired=True).state,'RETIRED')
        m.signal(s)
        with self.assertRaises(StaleHandle):m.pools['dense'].resolve(old,retired=True)
        with self.assertRaises(ContractError):m.signal(s)
    def test_rollback_all_stages(self):
        for stage in ('allocated','indexed','copied','publish'):
            m=eligible();old=m.frames[1]
            with self.assertRaises(ContractError):m.compact(1,fail_at=stage)
            self.assertIs(m.frames[1],old);self.assertEqual(len(m.pools['compact'].blocks),0)
            self.assertTrue(np.array_equal(m.read(1)[0],FEATURE))
    def test_full_compact_pool(self):
        m=eligible();m.pools['compact']=PagePool('compact',4096)
        with self.assertRaises(CapacityError):m.compact(1)
        self.assertEqual(m.frames[1].handle.pool,'dense');self.assertIsNone(m.frames[1].selection)
    def test_destroy_rebuild_with_pending_fence(self):
        m=eligible();old=m.frames[1].handle;f=m.submit_read(1);m.destroy()
        with self.assertRaises(ContractError):m.rebuild()
        with self.assertRaises(ContractError):m.read(1)
        m.signal(f);self.assertTrue(all(not p.blocks for p in m.pools.values()));m.rebuild();m.insert(0,FEATURE)
        with self.assertRaises(StaleHandle):m.pools['dense'].resolve(old,m.epoch)
    def test_mask_wrong_identity_and_frozen(self):
        m=eligible()
        with self.assertRaises(ContractError):m.validate_parameters(EpochContract(smr_policy='mtp'))
        with self.assertRaises(AttributeError):m.contract=EpochContract()
        self.assertEqual(m.block_table()[0]['base_offset_bytes'],0)
        with self.assertRaises(ContractError):m.freeze_masks(1,7,MASK)
        with self.assertRaises(ValueError):m.masks[1][1][0,0]=True
        for t in (6,9):
            with self.assertRaises(ContractError):m.begin(t)
    def test_all_layouts_and_empty_masks(self):
        for layout in ('A_dense','B_union','D_binary','E_gray','F_independent'):
            for mask in (MASK,np.zeros((4,4096),bool),np.ones((4,4096),bool)):
                m=eligible(layout);m.masks[1]=(m.frames[1].handle,mask.copy());m.compact(1)
                if layout!='A_dense':
                    with self.assertRaises(ContractError):m.read(1)
                for l in range(4):
                    for mode in ('strict','segment'):
                        data,ids=m.read(1,l,mode);self.assertTrue(np.array_equal(data,FEATURE[ids]));self.assertEqual(len(ids),int(mask[l].sum()))
                m.destroy();self.assertTrue(all(not p.blocks for p in m.pools.values()))
    def test_zero_and_one_reuse_boundaries(self):
        m=EpochManager();m.insert(0,FEATURE)
        for t in range(1,18):
            m.begin(t)
            if t==16:m.insert(16,FEATURE)
        m.freeze_masks(16,17,MASK)
        with self.assertRaises(ContractError):m.compact(16)
        m.destroy();self.assertTrue(all(not p.blocks for p in m.pools.values()))
        m=eligible();m.compact(1);m.read(1,0);m.begin(8);m.retire(1)
        self.assertNotIn(1,m.frames)
    def test_mask_stale_generation(self):
        m=EpochManager();m.insert(0,FEATURE);m.begin(1);m.insert(1,FEATURE);m.begin(2)
        h=m.frames[1].handle
        with self.assertRaises(StaleHandle):m.freeze_masks(1,2,MASK,source_handle=Handle(99,h.pool,h.block,h.generation))
    def test_pointer_independent_epoch(self):
        p=PointerStore()
        for f in range(17):p.insert(f,np.full((4,64),f,np.float32))
        value,ids=p.read(17,epoch=1);self.assertEqual(ids,[0]+list(range(16,1,-1)))
        self.assertEqual(value.shape,(64,64));self.assertNotIn(1,p.values)
        with self.assertRaises(StaleHandle):p.read(17,epoch=2)
        p.destroy()
        with self.assertRaises(StaleHandle):p.read(17)

if __name__=='__main__':unittest.main(verbosity=2)

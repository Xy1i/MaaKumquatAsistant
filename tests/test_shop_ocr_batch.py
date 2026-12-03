"""批量 OCR 只减少往返，不改变每个字段原来的 ROI、阈值或失败含义。"""
from pathlib import Path
import sys
from types import SimpleNamespace
import unittest
from unittest.mock import patch
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT/'agent'))
from shop_vision import ShopReader,ShopLayout,DEFAULT_ROIS
from test_name_fallback import FakeOCRContext

class BrokenBatchContext(FakeOCRContext):
    def __init__(self, break_mode):
        super().__init__()
        self.break_mode=break_mode
    def run_recognition(self, entry, image, pipeline_override):
        result=super().run_recognition(entry,image,pipeline_override)
        if pipeline_override[entry]['recognition']=='And':
            if self.break_mode=='missing':return None
            if self.break_mode=='short':result.raw_detail.pop()
            if self.break_mode=='bad':result.raw_detail[0]={'algorithm':'OCR','detail':{}}
            if self.break_mode=='swapped':result.raw_detail[0],result.raw_detail[1]=result.raw_detail[1],result.raw_detail[0]
        return result

class ShopOCRBatchTests(unittest.TestCase):
    def setUp(self):
        self.image=np.zeros((720,1266,3),dtype=np.uint8)
    def read(self, reader, image=None):
        with patch('shop_vision.selection_overlay',return_value=False):
            return reader.read(self.image if image is None else image)
    def test_one_native_request_contains_all_seventeen_original_regions(self):
        context=FakeOCRContext();reader=ShopReader(context)
        snapshot=self.read(reader)
        self.assertTrue(reader.last_batch_used)
        self.assertEqual(len(context.requests),1)
        self.assertEqual(len(context.requests[0]['all_of']),17)
        self.assertTrue(snapshot.is_open)
        self.assertEqual([card.name for card in snapshot.cards],['烬','蔚','娑娜','亚索','提莫'])
        self.assertTrue(all(spec['threshold']==.85 for spec in context.calls))
        self.assertTrue(next(spec for spec in context.calls if tuple(spec['roi'])==ShopLayout().price_boxes[0])['only_rec'])
    def test_empty_slot_does_not_short_circuit_other_fields(self):
        context=FakeOCRContext();layout=ShopLayout()
        context.values[layout.name_boxes[0]]=('',0.)
        context.values[layout.price_boxes[0]]=('',0.)
        reader=ShopReader(context);snapshot=self.read(reader)
        self.assertTrue(reader.last_batch_used)
        self.assertEqual(len(context.requests),1)
        self.assertTrue(snapshot.cards[0].empty)
        self.assertEqual(snapshot.cards[4].name,'提莫')
    def test_gold_ocr_can_be_skipped_after_the_starting_balance_is_recorded(self):
        context=FakeOCRContext();reader=ShopReader(context)
        self.assertEqual(self.read(reader).gold,15)
        reader.read_gold=False
        context.values[DEFAULT_ROIS['gold']]=('',0.)
        changed=self.image.copy();changed[559:583,619:668]=255
        before=len(context.calls)
        snapshot=self.read(reader,changed)
        self.assertIsNone(snapshot.gold)
        self.assertNotIn('unreadable_gold',snapshot.errors)
        self.assertFalse(reader.last_reads['gold'].valid)
        self.assertFalse(any(tuple(spec['roi'])==DEFAULT_ROIS['gold'] for spec in context.calls[before:]))
    def test_skipping_gold_removes_its_region_from_a_fresh_batch(self):
        context=FakeOCRContext();reader=ShopReader(context);reader.read_gold=False
        snapshot=self.read(reader)
        self.assertEqual(len(context.requests[0]['all_of']),16)
        self.assertFalse(any(tuple(spec['roi'])==DEFAULT_ROIS['gold'] for spec in context.calls))
        self.assertIsNone(snapshot.gold)
        self.assertNotIn('unreadable_gold',snapshot.errors)
    def test_low_name_score_keeps_raw_box_for_catalogue_fallback(self):
        context=FakeOCRContext();roi=ShopLayout().name_boxes[0]
        context.values[roi]=('烬',.74)
        reader=ShopReader(context);self.read(reader)
        result=reader.last_reads['hero_0']
        self.assertFalse(result.valid)
        self.assertEqual(len(context.requests),1)
        # 与原读取相同：不启用候选时不接受低分文字。
        self.assertEqual(result.text,'')
        context.values[roi]=('烬',.74)
        reader=ShopReader(context,name_matcher=SimpleNamespace(names=frozenset(['烬','蔚','娑娜','亚索','提莫']),match=lambda crop:{'accepted':False}))
        self.read(reader)
        self.assertEqual(reader.last_name_matches[0]['raw_box'],context.boxes[roi])
        self.assertEqual(reader.last_name_matches[0]['raw_score'],.74)
    def test_invalid_batch_structure_falls_back_to_individual_ocr(self):
        for mode in ['missing','short','bad','swapped']:
            with self.subTest(mode=mode):
                context=BrokenBatchContext(mode);reader=ShopReader(context)
                snapshot=self.read(reader)
                self.assertFalse(reader.last_batch_used)
                self.assertEqual(len(context.requests),18)
                self.assertEqual((snapshot.gold,snapshot.level,snapshot.stage),(15,3,'2-1'))
                self.assertEqual(snapshot.cards[4].name,'提莫')
    def test_changed_field_and_single_reads_do_not_reuse_old_results(self):
        context=FakeOCRContext();reader=ShopReader(context)
        self.assertEqual(self.read(reader).gold,15)
        context.values[DEFAULT_ROIS['gold']]=('12',.99)
        changed=self.image.copy();changed[560,620]=1
        self.assertEqual(self.read(reader,changed).gold,12)
        self.assertEqual(len(context.requests),2)
        context.values[DEFAULT_ROIS['gold']]=('11',.99)
        changed[560,620]=2
        result=reader.read_text(changed,DEFAULT_ROIS['gold'])
        self.assertEqual(result.text,'11')
        self.assertEqual(len(context.requests),3)
        self.assertEqual(reader._batch_results,{})
        self.assertIsNone(reader._batch_image)
    def test_pixels_outside_ocr_regions_reuse_only_identical_regions(self):
        context=FakeOCRContext();reader=ShopReader(context)
        self.read(reader)
        changed=self.image.copy();changed[100,100]=255
        snapshot=self.read(reader,changed)
        self.assertEqual(snapshot.gold,15)
        self.assertEqual(len(context.requests),1)
        self.assertEqual(reader.last_ocr_stats,{'rpc_calls':0,'cache_hits':17})
    def test_one_changed_pixel_invalidates_only_that_region(self):
        context=FakeOCRContext();reader=ShopReader(context)
        self.read(reader)
        changed=self.image.copy();x,y,_,_=ShopLayout().name_boxes[0];changed[y,x]=1
        context.values[ShopLayout().name_boxes[0]]=('蔚',.99)
        snapshot=self.read(reader,changed)
        self.assertEqual(snapshot.cards[0].name,'蔚')
        self.assertEqual(len(context.requests),2)
        self.assertEqual(len(context.requests[-1]['all_of']),1)
        self.assertEqual(reader.last_ocr_stats,{'rpc_calls':1,'cache_hits':16})
    def test_failed_ocr_is_attempted_again_even_when_pixels_are_identical(self):
        context=FakeOCRContext();roi=ShopLayout().name_boxes[0]
        context.values[roi]=('烬',.74)
        reader=ShopReader(context)
        self.read(reader)
        context.values[roi]=('烬',.99)
        snapshot=self.read(reader)
        self.assertEqual(snapshot.cards[0].name,'烬')
        self.assertEqual(len(context.requests),2)
        self.assertEqual(len(context.requests[-1]['all_of']),1)
        self.assertEqual(reader.last_ocr_stats,{'rpc_calls':1,'cache_hits':16})
    def test_two_detected_rounds_remain_ambiguous_inside_batch(self):
        class AmbiguousContext(FakeOCRContext):
            def one(self,params):
                result=super().one(params)
                if tuple(params['roi'])==DEFAULT_ROIS['stage']:
                    result.raw_detail['all'].append({'text':'1-4','score':.99,'box':[514,7,24,16]})
                return result
        reader=ShopReader(AmbiguousContext());snapshot=self.read(reader)
        self.assertTrue(reader.last_batch_used)
        self.assertIsNone(snapshot.stage)
        self.assertIn('unreadable_stage',snapshot.errors)

if __name__=='__main__':unittest.main()

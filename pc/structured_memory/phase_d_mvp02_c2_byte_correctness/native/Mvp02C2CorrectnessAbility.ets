import { UIAbility } from '@kit.AbilityKit';
import { window } from '@kit.ArkUI';
export default class Mvp02C2CorrectnessAbility extends UIAbility {
  onWindowStageCreate(stage: window.WindowStage): void {
    stage.getMainWindow().then((main: window.Window) => { main.setWindowKeepScreenOn(true); });
    stage.loadContent('pages/Mvp02C2Correctness');
  }
}

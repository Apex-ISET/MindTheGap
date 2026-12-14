# 课题组上传说明

接受邀请后，在[仓库首页](README.md)进入自己负责的方法目录。源代码放在 `src/`，预处理脚本放在 `preprocessing/`，其余文件由负责人自行安排。

## 用网页上传

1. 在仓库首页进入负责的目录，例如 `DiagFusion/`。
2. 点 **Add file → Upload files**，拖入代码目录里的文件，避免重复套一层同名目录。保留代码内部的相对路径。
3. 检查文件列表，写明本次更新。建议选择新分支，点击 **Propose changes** 或 **Commit changes**，再按页面提示创建 Pull Request。若选用分支，后续更新也请在该分支上进行。
4. 在同一分支打开对应目录的 README.md，点击铅笔，补充实际命令、依赖、数据版本和预期输出。注明已验证的范围。
5. 在 Pull Request 中写明对应的论文实验或图表、已跑通的命令和尚未验证的部分。由组内核对后合并。

## 用 Git 上传

以下以 DiagFusion 为例。已有本地仓库时，从仓库根目录更新 main 后创建分支。

```bash
git clone https://github.com/DuoLaFeiMeng520/MindTheGap.git
cd MindTheGap
git switch -c upload/diagfusion
# 将文件复制到 DiagFusion/ 并更新该目录中的说明
git add DiagFusion/
git diff --cached --stat
git commit -m "Add DiagFusion implementation and run instructions"
git push -u origin upload/diagfusion
```

推送后在仓库页面选择 **Compare & pull request**。

## 提交前检查

- 上传实际使用的版本，注明第三方代码来源，保留许可证。尚未确认再分发权限的代码或数据仅给出获取步骤。
- 原始数据、大型模型、完整运行日志、虚拟环境留在仓库外。网页上传前也要手动检查，不能依赖 .gitignore。
- 删除账号密码、令牌、服务器地址、个人路径及敏感标注。使用相对路径或配置示例。
- 说明如何从输入得到论文结果。优先提供可直接复制的命令和小型校验例子。

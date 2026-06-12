##############################################
        # EDA graph - business question1
##############################################

import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.ticker as mtick
import seaborn as sns
import matplotlib.colors as mcolors
from mpl_toolkits.axes_grid1 import make_axes_locatable

df = pd.read_csv('./subreddits_engagement_metrics.csv')

df_top = df.sort_values('num_comments', ascending=False).head(15)

# Continuous colormap blue
cmap = mcolors.LinearSegmentedColormap.from_list('light_dark_blue', ['#add8e6', '#00008b'])

# Normalize mean_controversiality for color mapping
norm = plt.Normalize(df_top['mean_controversiality'].min(), df_top['mean_controversiality'].max())
colors = cmap(norm(df_top['mean_controversiality'].values))

# Set figure size
fig, ax1 = plt.subplots(figsize=(14,8))  # slightly wider for better spacing

# Bar chart for num_comments
sns.barplot(
    x='subreddit',
    y='num_comments',
    data=df_top,
    ax=ax1,
    palette=colors
)

ax1.yaxis.set_major_formatter(mtick.StrMethodFormatter('{x:,.0f}'))  # format y-axis
ax1.set_ylabel('Number of Comments', fontsize=13)
ax1.set_xlabel('Subreddit', fontsize=13)
ax1.tick_params(axis='y')
ax1.set_xticklabels(df_top['subreddit'], rotation=45, ha='right')

# Create second y-axis for mean_score
ax2 = ax1.twinx()
sns.lineplot(
    x='subreddit',
    y='mean_score',
    data=df_top,
    ax=ax2,
    color='orange',
    linewidth=3,
    marker='o',
    label = 'Mean Score'
)
ax2.set_ylabel('Mean Score', fontsize=13)
ax2.tick_params(axis='y')


# Add colorbar for mean_controversiality
sm = plt.cm.ScalarMappable(cmap=cmap, norm=norm)
sm.set_array([])  # required for older matplotlib versions
cax = fig.add_axes([0.65, 0.8, 0.2, 0.03])
cbar = fig.colorbar(sm, cax=cax, orientation='horizontal')
cbar.set_label('Mean Controversiality', fontsize=12)

fig.suptitle(
    'Top 15 Subreddits: Number of Comments and Mean Score',
    fontsize=18
)
# Show plot
plt.show()

# save plot
fig.savefig('../../data/plots/subreddits_engagement_metrics.png', dpi=300, bbox_inches="tight")